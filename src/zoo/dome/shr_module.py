'''
Selective High-Resolution Patch Re-embedding (SHR) -- v2

v2 change over v1:
    v1 used a SINGLE bounding box over all high-density pixels. On dense
    scenes (VisDrone, objects spread across frame) this box covered ~100%
    of the image, destroying SHR's selectivity (unit test: box_frac=1.0).

    v2 uses CONNECTED-COMPONENT labeling to find DISJOINT high-density
    clusters and processes each as a separate box. Spread-out scenes get
    multiple small boxes instead of one giant box, preserving selectivity.

    A max_area_frac cap skips a component if it still covers more than a
    threshold of the image (fallback: that region stays at base resolution).

All comments in English (UTF-8 safety under torchrun/DDP).

Prerequisite verified: alignment to FIXED stride-8 backbone feature
converges to cosine ~0.81 (preliminary experiment).
'''

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from skimage.measure import label as cc_label
    _HAS_SKIMAGE = True
except Exception:
    _HAS_SKIMAGE = False


class PatchReembed(nn.Module):
    '''Re-embed region pixels at stride-4, project to stride-8 semantic space.'''

    def __init__(self, patch_size=4, in_chans=3, embed_dim=256):
        super().__init__()
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, pixels):
        x = self.patch_embed(pixels)
        N, C, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(self.proj(x))
        x = x.transpose(1, 2).view(N, C, h, w)
        return x


class SHRModule(nn.Module):
    '''
    Selective High-Resolution patch re-embedding (v2, multi-region).

    Args:
        embed_dim       : feature dim (256)
        density_thresh  : threshold tau on normalized density map
        merge_mode      : 'replace' or 'add'
        use_token_type  : add learnable type embeddings
        min_region_cells: skip components smaller than this many s8 cells
        max_area_frac   : skip a component covering more than this frac of grid
    '''

    def __init__(self, embed_dim=256, density_thresh=0.1,
                 merge_mode='replace', use_token_type=True,
                 min_region_cells=4, max_area_frac=0.5,
                 select_topk_frac=0.2, dilate_k=5, max_boxes=8):
        '''
        select_topk_frac: select the top fraction of stride-8 cells by
            density as "high-density", instead of a fixed absolute
            threshold. This is robust to the initial (untrained) DeFE
            output, which is nearly uniform (~0.6 mean) and would make a
            fixed threshold select either everything or nothing.

            The absolute density_thresh is kept only as a lower floor:
            a cell must be in the top-k fraction AND above density_thresh.
        '''
        super().__init__()
        self.embed_dim = embed_dim
        self.density_thresh = density_thresh
        self.merge_mode = merge_mode
        self.use_token_type = use_token_type
        self.min_region_cells = min_region_cells
        self.max_area_frac = max_area_frac
        self.select_topk_frac = select_topk_frac
        self.dilate_k = dilate_k
        self.max_boxes = max_boxes

        self.reembed = PatchReembed(patch_size=4, in_chans=3, embed_dim=embed_dim)

        if use_token_type:
            self.type_embed = nn.Parameter(torch.zeros(2, embed_dim))
            nn.init.normal_(self.type_embed, std=0.02)

        # logging: running EMA of box count / area, printed from rank 0
        self.log_interval = 200
        self._call_count = 0
        self._ema_boxes = 0.0
        self._ema_area = 0.0
        self._ema_decay = 0.98

    def _component_boxes(self, mask_s8):
        '''
        mask_s8 : [H8, W8] bool tensor
        returns : list of (y0, x0, y1, x1), one per connected component

        A morphological dilation is applied first to merge fragmented
        top-k cells into coherent regions, drastically reducing the number
        of tiny boxes. Boxes are then capped at max_boxes, keeping the
        largest ones (by area).
        '''
        H8, W8 = mask_s8.shape
        total = H8 * W8
        boxes = []

        if mask_s8.sum() == 0:
            return boxes

        # dilation via max-pool to merge nearby cells (kernel = dilate_k)
        if self.dilate_k > 1:
            m_t = mask_s8.float().view(1, 1, H8, W8)
            pad = self.dilate_k // 2
            m_t = F.max_pool2d(m_t, kernel_size=self.dilate_k,
                               stride=1, padding=pad)
            mask_s8 = (m_t.view(H8, W8) > 0)

        m = mask_s8.detach().cpu().numpy()

        cand = []
        if _HAS_SKIMAGE:
            lab = cc_label(m, connectivity=2)
            n = int(lab.max())
            for k in range(1, n + 1):
                ys, xs = (lab == k).nonzero()
                if ys.size < self.min_region_cells:
                    continue
                y0, x0 = int(ys.min()), int(xs.min())
                y1, x1 = int(ys.max()) + 1, int(xs.max()) + 1
                # clamp to grid (dilation padding can push past edges)
                y0 = max(0, y0); x0 = max(0, x0)
                y1 = min(H8, y1); x1 = min(W8, x1)
                area = (y1 - y0) * (x1 - x0)
                if area / total > self.max_area_frac:
                    continue
                cand.append((area, (y0, x0, y1, x1)))
        else:
            nz = torch.nonzero(mask_s8)
            y0 = nz[:, 0].min().item(); x0 = nz[:, 1].min().item()
            y1 = nz[:, 0].max().item() + 1; x1 = nz[:, 1].max().item() + 1
            area = (y1 - y0) * (x1 - x0)
            if area / total <= self.max_area_frac:
                cand.append((area, (y0, x0, y1, x1)))

        # keep the largest max_boxes regions
        cand.sort(key=lambda t: t[0], reverse=True)
        boxes = [b for _, b in cand[:self.max_boxes]]
        return boxes

    def forward(self, img_inputs, proj_feats, density_map, backbone_s8):
        '''
        Args:
            img_inputs  : [B, 3, H, W] original pixels
            proj_feats  : list; proj_feats[1] is stride-8 [B, C, H8, W8]
            density_map : [B, 1, H, W] normalized density
            backbone_s8 : [B, C, H8, W8] FIXED alignment target
        Returns:
            merged_s8   : [B, C, H8, W8]
            align_loss  : scalar
            stats       : dict (avg_boxes, avg_area_frac) for logging
        '''
        B, C, H8, W8 = proj_feats[1].shape
        _, _, H, W = img_inputs.shape
        device = proj_feats[1].device

        merged_s8 = proj_feats[1].clone()
        align_terms = []

        density_s8 = F.interpolate(
            density_map, size=(H8, W8), mode='bilinear', align_corners=False
        )

        total_boxes = 0
        total_area_frac = 0.0

        for b in range(B):
            d = density_s8[b, 0]  # [H8, W8]
            # Adaptive selection: top-k fraction by density (robust to the
            # near-uniform initial DeFE output). A fixed threshold selects
            # all-or-nothing early in training.
            n_cells = d.numel()
            k = max(int(n_cells * self.select_topk_frac), 1)
            flat = d.flatten()
            kth_val = torch.topk(flat, k, largest=True).values.min()
            # high-density = top-k AND above absolute floor
            mask_b = (d >= kth_val) & (d > self.density_thresh)
            boxes = self._component_boxes(mask_b)
            total_boxes += len(boxes)

            for (y0, x0, y1, x1) in boxes:
                total_area_frac += (y1 - y0) * (x1 - x0) / (H8 * W8)

                py0, px0 = y0 * 8, x0 * 8
                py1, px1 = min(y1 * 8, H), min(x1 * 8, W)
                if py1 <= py0 or px1 <= px0:
                    continue

                pix_crop = img_inputs[b:b+1, :, py0:py1, px0:px1]
                t_hi = self.reembed(pix_crop)

                tgt = backbone_s8[b:b+1, :, y0:y1, x0:x1].detach()
                t_hi_s8 = F.adaptive_avg_pool2d(t_hi, tgt.shape[-2:])

                l2 = F.mse_loss(t_hi_s8, tgt)
                t_flat = t_hi_s8.permute(0, 2, 3, 1).reshape(-1, C)
                f_flat = tgt.permute(0, 2, 3, 1).reshape(-1, C)
                cos = F.cosine_similarity(t_flat, f_flat, dim=-1)
                l_cos = (1.0 - cos).mean()
                align_terms.append(l2 + 0.5 * l_cos)

                region = t_hi_s8
                if self.use_token_type:
                    region = region + self.type_embed[1].view(1, C, 1, 1)

                if self.merge_mode == 'replace':
                    merged_s8[b:b+1, :, y0:y1, x0:x1] = region
                else:
                    base = merged_s8[b:b+1, :, y0:y1, x0:x1]
                    if self.use_token_type:
                        base = base + self.type_embed[0].view(1, C, 1, 1)
                    merged_s8[b:b+1, :, y0:y1, x0:x1] = base + region

        if len(align_terms) > 0:
            align_loss = torch.stack(align_terms).mean()
        else:
            align_loss = torch.zeros((), device=device)

        cur_boxes = total_boxes / max(B, 1)
        cur_area = total_area_frac / max(B, 1)
        stats = {'avg_boxes': cur_boxes, 'avg_area_frac': cur_area}

        # training-time logging (rank 0 only, every log_interval calls)
        if self.training:
            self._call_count += 1
            d = self._ema_decay
            self._ema_boxes = d * self._ema_boxes + (1 - d) * cur_boxes
            self._ema_area = d * self._ema_area + (1 - d) * cur_area
            if self._call_count % self.log_interval == 0:
                is_rank0 = True
                try:
                    import torch.distributed as dist
                    if dist.is_available() and dist.is_initialized():
                        is_rank0 = (dist.get_rank() == 0)
                except Exception:
                    pass
                if is_rank0:
                    print(f"[SHR] step {self._call_count}: "
                          f"ema_boxes={self._ema_boxes:.2f} "
                          f"ema_area_frac={self._ema_area:.3f} "
                          f"align_loss={align_loss.item():.4f}",
                          flush=True)

        return merged_s8, align_loss, stats
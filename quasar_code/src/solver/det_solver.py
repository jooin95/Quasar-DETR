"""
Copied from D-FINE (https://github.com/Peterande/D-FINE)
Copyright(c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import datetime
import json
import time
import os
import math

import torch

from ..misc import dist_utils, stats
from ._solver import BaseSolver
from .det_engine import evaluate, train_one_epoch


class DetSolver(BaseSolver):
    def fit(
        self,
    ):
        self.train()
        args = self.cfg

        if isinstance(self.cfg.train_dataloader.collate_fn.base_size, str):
            try:
                self.cfg.train_dataloader.collate_fn.base_size = int(self.cfg.train_dataloader.collate_fn.base_size)
            except ValueError:
                try:
                    self.cfg.train_dataloader.collate_fn.base_size = self.cfg.train_dataloader.collate_fn.base_size.strip('()[]')
                    self.cfg.train_dataloader.collate_fn.base_size = tuple(int(x.strip()) for x in self.cfg.train_dataloader.collate_fn.base_size.split(','))
                except:
                    raise ValueError(f"Cannot convert base_size string '{self.cfg.train_dataloader.collate_fn.base_size}' to valid size format")

        self.patience = 6
        self.not_improved_count = 0
        self.stage2_reload = "stage1"

        # DAR: calflops wraps module forwards to count, which collides with the
        # wrappers wire_dar installs and errors on a targets-less call. Informational
        # only -- the real training forward+backward is verified by verify_dar.py.
        try:
            n_parameters, model_stats = stats(self.cfg)
        except Exception as _e:
            print(f"[stats] FLOPs profiling skipped: {type(_e).__name__}: {_e}")
            n_parameters = sum(p.numel() for p in self.model.parameters()
                               if p.requires_grad)
            model_stats = {}
        except Exception as _e:
            print(f"[stats] FLOPs profiling skipped: {type(_e).__name__}: {_e}")
            n_parameters = sum(p.numel() for p in self.model.parameters()
                               if p.requires_grad)
            model_stats = {}
        print(model_stats)
        print("-" * 42 + "Start training" + "-" * 43)
        _p2p = os.environ.get("DOME_P2P_START")
        if _p2p is not None:   # [patch][P2P] -t 로 가중치만 실은 뒤 ep(_p2p+1) 부터.  lr 도 그 시점으로
            self.last_epoch = int(_p2p)
            _w = self.lr_warmup_scheduler
            if _w is not None:   # [patch][P2P] 워밍업은 ep0 에 끝난 것으로: lr 을 기준값으로 되돌리고 종료 표시
                assert hasattr(_w, "warmup_end_values") and hasattr(_w, "warmup_duration"), "[P2P] warmup 속성 이름 확인"
                for _g, _v in zip(self.optimizer.param_groups, _w.warmup_end_values):
                    _g["lr"] = _v
                _w.last_step = _w.warmup_duration
                assert _w.finished()
            for _ in range(int(_p2p) + 1):
                self.lr_scheduler.step()
            # [patch][P2P2] 워밍업 재가동 (C530): optimizer 가 새것(AdamW 모멘트 0)이라 첫 스텝이 lr 크기로 민다.
            # 목표 = ep(_p2p+1) 스케줄 lr, 기존 LinearWarmup 길이 그대로 0→목표.  끝나면 원래대로 에폭 끝에 lr_scheduler.step()
            if _w is not None:
                _w.warmup_end_values = [g["lr"] for g in self.optimizer.param_groups]
                _w.last_step = -1
                _w.step()
                assert not _w.finished() and _w.last_step == 0
            # [patch][P2P2] EMA updates 이어받기 (C526): 가중치는 이미 같다 (-t 가 ckpt 의 ema.module 을 model 에 싣고
            # EMA 는 그 뒤 생성 — _solver.py 125·144·260줄).  updates 만 ckpt 값으로 → decay 램프 없이 원래 2단계와 같은 감쇠
            if self.ema is not None:
                assert self.cfg.tuning, "[P2P] -t 없이 DOME_P2P_START 를 줄 수 없다"
                _st = torch.load(self.cfg.tuning, map_location="cpu", weights_only=False)
                assert "ema" in _st and "updates" in _st["ema"], "[P2P] ckpt 에 ema.updates 없음"
                self.ema.updates = int(_st["ema"]["updates"])
                del _st
            if dist_utils.is_main_process():
                print(f"[patch][P2P] start after ep{_p2p} · 목표 lr {[round(v, 8) for v in (_w.warmup_end_values if _w is not None else [g['lr'] for g in self.optimizer.param_groups])][:3]}"
                      f" · 워밍업 {getattr(_w, 'warmup_duration', 0)}스텝 재가동 · 지금 lr {[g['lr'] for g in self.optimizer.param_groups][:3]}"
                      f" · EMA updates {getattr(self.ema, 'updates', None)}", flush=True)
        print(f"[patch][STAGE2] NO_REWIND={os.environ.get('DOME_NO_REWIND','0')} S2_COSINE={os.environ.get('DOME_S2_COSINE')}")
        top1 = 0
        best_stat = {
            "epoch": -1,
        }
        if self.last_epoch > 0:
            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device,
            )
            for k in test_stats:
                best_stat["epoch"] = self.last_epoch
                best_stat[k] = test_stats[k][0]
                top1 = test_stats[k][0]
                print(f"best_stat: {best_stat}")

        best_stat_print = best_stat.copy()
        start_time = time.time()
        start_epoch = self.last_epoch + 1
        for epoch in range(start_epoch, args.epoches):
            self.train_dataloader.set_epoch(epoch)
            # self.train_dataloader.dataset.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            if epoch == self.train_dataloader.collate_fn.stop_epoch:
                if dist_utils.is_dist_available_and_initialized():
                    torch.distributed.barrier()
                if os.environ.get("DOME_P2P_START") is None:   # [patch][P2P] 플러그인 런은 재로드 없음 (새 모듈 보존)
                    self.load_resume_state(str(self.output_dir / "best_stg1.pth"))
                self.ema.decay = self.train_dataloader.collate_fn.ema_restart_decay
                print(f"Refresh EMA at epoch {epoch} with decay {self.ema.decay}")

            # [patch][S2_COSINE] 2단계 lr 을 코사인으로 낮춘다.  env 없으면 원본과 동일
            _s2c = os.environ.get("DOME_S2_COSINE")
            if _s2c is not None and epoch >= self.train_dataloader.collate_fn.stop_epoch:
                _stop = self.train_dataloader.collate_fn.stop_epoch
                if not hasattr(self, "_s2_lr0"):
                    self._s2_lr0 = [g["lr"] for g in self.optimizer.param_groups]
                _t = (epoch - _stop) / max(1, args.epoches - 1 - _stop)
                _f = float(_s2c) + (1 - float(_s2c)) * 0.5 * (1 + math.cos(math.pi * _t))
                for _g, _l0 in zip(self.optimizer.param_groups, self._s2_lr0):
                    _g["lr"] = _l0 * _f
                if dist_utils.is_main_process():
                    print(f"[patch][S2_COSINE] epoch {epoch} factor {_f:.4f} lr0 {self._s2_lr0[0]:.2e}")
            print("Train starting...")


            # DUALPOP: let the criterion gate its router loss by epoch (warmup)
            if hasattr(self.criterion, "set_epoch"):
                self.criterion.set_epoch(epoch)
            train_stats = train_one_epoch(
                self.model,
                self.criterion,
                self.train_dataloader,
                self.optimizer,
                self.device,
                epoch,
                max_norm=args.clip_max_norm,
                print_freq=args.print_freq,
                ema=self.ema,
                scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer,
            )


            print("Training state finished.")

            if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                self.lr_scheduler.step()

            self.last_epoch += 1

            if self.output_dir and epoch < self.train_dataloader.collate_fn.stop_epoch:
                checkpoint_paths = [self.output_dir / "last.pth"]
                # extra checkpoint before LR drop and every 100 epochs
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f"checkpoint{epoch:04}.pth")
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(self.state_dict(), checkpoint_path)

            module = self.ema.module if self.ema else self.model

            print("Evaluate state starting...")

            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device,
            )

            # SIZEW_INSTRUMENT_BEGIN: per-size AP logging (catch tiny-up/medium-down)
            try:
                from src.misc import dist_utils as _du
                if _du.is_main_process():
                    _key = list(test_stats.keys())[0]
                    _st = test_stats[_key]
                    if len(_st) >= 8:
                        # coco_eval_bbox is [AP, AP25, AP50, AP75, vt, t, s, m, ...]
                        # under the AI-TOD areaRng; the bands start at index 4.
                        print(f"[SIZEW] ep{epoch} AP={_st[0]:.4f} AP50={_st[2]:.4f} "
                              f"AP75={_st[3]:.4f} "
                              f"vt={_st[4]:.4f} t={_st[5]:.4f} "
                              f"s={_st[6]:.4f} m={_st[7]:.4f}")
            except Exception as _e:
                print(f"[SIZEW] logging skipped: {_e}")
            # SIZEW_INSTRUMENT_END
            # TODO
            for k in test_stats:
                if self.writer and dist_utils.is_main_process():
                    for i, v in enumerate(test_stats[k]):
                        self.writer.add_scalar(f"Test/{k}_{i}".format(k), v, epoch)

                if k in best_stat:
                    best_stat["epoch"] = (
                        epoch if test_stats[k][0] > best_stat[k] else best_stat["epoch"]
                    )
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat["epoch"] = epoch
                    best_stat[k] = test_stats[k][0]

                if best_stat[k] > top1:
                    best_stat_print["epoch"] = epoch
                    self.not_improved_count = 0
                    top1 = best_stat[k]
                    if self.output_dir:
                        if epoch >= self.train_dataloader.collate_fn.stop_epoch:
                            dist_utils.save_on_master(
                                self.state_dict(), self.output_dir / "best_stg2.pth"
                            )
                        else:
                            dist_utils.save_on_master(
                                self.state_dict(), self.output_dir / "best_stg1.pth"
                            )
                else:
                    self.not_improved_count += 1

                best_stat_print[k] = max(best_stat[k], top1)
                print(f"current_stat: {test_stats[k][0]}")
                print(f"best_stat: {best_stat_print}")  # global best

                if best_stat["epoch"] == epoch and self.output_dir:
                    if epoch >= self.train_dataloader.collate_fn.stop_epoch:
                        if test_stats[k][0] > top1:
                            top1 = test_stats[k][0]
                            dist_utils.save_on_master(
                                self.state_dict(), self.output_dir / "best_stg2.pth"
                            )
                    else:
                        top1 = max(test_stats[k][0], top1)
                        dist_utils.save_on_master(
                            self.state_dict(), self.output_dir / "best_stg1.pth"
                        )

                elif epoch >= self.train_dataloader.collate_fn.stop_epoch:
                    if self.not_improved_count >= self.patience and os.environ.get("DOME_NO_REWIND", "0") != "1":
                        best_stat = {
                            "epoch": -1,
                        }
                        self.ema.decay -= 0.0001
                        self.not_improved_count = 0
                        if self.stage2_reload == "stage2":
                            self.load_resume_state(str(self.output_dir / "best_stg2.pth"))
                        else:
                            self.load_resume_state(str(self.output_dir / "best_stg1.pth"))
                        print(f"Refresh EMA at epoch {epoch} with decay {self.ema.decay}")
                    else:
                        print(f"Tolerate undesirable result for patience: {self.not_improved_count} / {self.patience} ")

            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                **{f"test_{k}": v for k, v in test_stats.items()},
                "epoch": epoch,
                "n_parameters": n_parameters,
            }

            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                # for evaluation logs
                if coco_evaluator is not None:
                    (self.output_dir / "eval").mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ["latest.pth"]
                        if epoch % 50 == 0:
                            filenames.append(f"{epoch:03}.pth")
                        for name in filenames:
                            torch.save(
                                coco_evaluator.coco_eval["bbox"].eval,
                                self.output_dir / "eval" / name,
                            )

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print("Training time {}".format(total_time_str))

    def val(
        self,
    ):
        self.eval()

        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(
            module,
            self.criterion,
            self.postprocessor,
            self.val_dataloader,
            self.evaluator,
            self.device,
        )

        if self.output_dir:
            dist_utils.save_on_master(
                coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth"
            )

        return

import torch
import sys
import csv
import time
import argparse
import logging
import os
import json
import numpy as np
import subprocess
import wandb
from torch import log, nn, optim
import torch.nn.functional as F  
from torch.utils.data import DataLoader
from model import predictor
from utils.train_utils import *
from model.planner import MotionPlanner
from model.predictor import Predictor
from model.predictorvae import PredictorVAE
import warnings

warnings.filterwarnings(
    "ignore",
    message="The PyTorch API of nested tensors is in prototype stage"
)


# =========================
"""Train a single epoch"""
# =========================

def train_epoch_joint(data_loader, predictor, planner, optimizer, use_planning):

    epoch_loss = []
    epoch_metrics = []
    current = 0
    size = len(data_loader.dataset)
    start_time = time.time()

    predictor.train()

    for batch_idx, batch in enumerate(data_loader):
        ego          = batch[0].to(args.device)
        neighbors    = batch[1].to(args.device)
        ground_truth = batch[2].to(args.device)
        map_segments = None
        map_mask     = None
        if len(batch) >= 5:
            map_segments = batch[3].to(args.device)  # (B,M,4)
            map_mask     = batch[4].to(args.device)  # (B,M)

        current_state = torch.cat([ego.unsqueeze(1), neighbors[..., :-1]], dim=1)[:, :, -1]

        # weights: máscara para vecinos presentes (no-0)
        weights = torch.ne(ground_truth[:, 1:, :, :2], 0)

        # ========================================================
        # if batch_idx == 0:
        #     print(f"\n=== Tensor Shapes in GPU ===")
        #     print(f"ego.shape: {ego.shape}")
        #     print(f"neighbors.shape: {neighbors.shape}")
        #     print(f"ground_truth.shape: {ground_truth.shape}")
        #     print(f"ego device: {ego.device}")
        # ========================================================
        optimizer.zero_grad()

        # ======================================================================
        """ ACOORDING TO THE PREDICTOR YOU CHOSE (PREDICTORVAE OR PREDICTOR)"""
        # ======================================================================

        # ================
        """PredictorVAE"""
        # ================

        if args.predictor == "PredictorVAE":
            
            # ===================
            """if use_map"""
            # ===================
            if map_segments is None:
                plans, predictions, cost_function_weights, mu, logvar, priori_mu, priori_logvar = predictor(
                    ego, neighbors, ground_truth)
            else:
                plans, predictions, cost_function_weights, mu, logvar, priori_mu, priori_logvar = predictor(
                    ego, neighbors, ground_truth, map_segments, map_mask)

            plan_trajs = torch.stack([kinematic_model(plans[:, i], ego[:, -1])[:, :, :2] for i in range(1)],dim=1)  # (B,1,T,2)

            # ================================
            """learning prior - use_prior """
            # ================================
            if args.use_prior:
                _, pred_loss, kl_loss = VAE_loss(plan_trajs, predictions, ground_truth, weights, mu, logvar,
                    ego_in_pred_loss=not use_planning, beta=args.beta_kl,
                    prior_mu=priori_mu, prior_logvar=priori_logvar)
            else:
                _, pred_loss, kl_loss = VAE_loss(plan_trajs, predictions, ground_truth, weights, mu, logvar,
                    ego_in_pred_loss=not use_planning, beta=args.beta_kl)

            base_loss = (args.lambda_pred * pred_loss + args.lambda_score * kl_loss)

            

            # ====================
            """With Planning"""
            # ====================

            if use_planning:

                # ======================================================================
                if batch_idx == 0:
                    print_cost_weights(cost_function_weights, args.use_map)
                # =======================================================================

                plan = plans[:, 0]  # (B, T, 2)     # (B, T, 9) con controles del modo 0, que es el único modo en PredictorVAE
                prediction = predictions[:, 0] 

                w = torch.nan_to_num(cost_function_weights, nan=1.0, posinf=20.0, neginf=1e-2)
                w = torch.clamp(w, min=1e-2, max=20.0)

                gt_ego = ground_truth[:, 0, :, :2]
                planner_inputs = {
                    "control_variables": plan.view(ego.shape[0], 24),
                    "predictions": prediction,
                    "current_state": current_state,
                    "gt_trajectory": gt_ego,

                    "w_acc":          w[:, 0].unsqueeze(1),
                    "w_jerk":         w[:, 1].unsqueeze(1),
                    "w_omega":        w[:, 2].unsqueeze(1),
                    "w_omega_change": w[:, 3].unsqueeze(1),
                    "w_collision":    w[:, 4].unsqueeze(1),
                    "w_speed_limit":  w[:, 5].unsqueeze(1),
                    "w_endpoint_goal": w[:, 6].unsqueeze(1),
                    }
                if getattr(planner, "use_map", False):
                    if map_segments is None or map_mask is None:
                        raise ValueError("planner.use_map=True requiere map_segments y map_mask")

                    if w.shape[1] < 8:
                        raise ValueError(
                            f"El planner con mapa requiere 8 pesos, pero la red produjo {w.shape[1]}."
                        )

                    planner_inputs["map_segments"] = map_segments.to(
                        device=plan.device,
                        dtype=plan.dtype
                    )

                    planner_inputs["map_mask"] = map_mask.to(
                        device=plan.device,
                        dtype=plan.dtype
                    )

                    planner_inputs["w_obstacle"] = w[:, 7].unsqueeze(1)
                
                planner_inputs = add_map_inputs_to_planner(
                    planner_inputs=planner_inputs,
                    planner=planner,
                    map_segments=map_segments,
                    map_mask=map_mask,
                    batch_size=ego.shape[0],
                    device=ego.device,
                    dtype=plan.dtype,
                )

                final_values, info = planner.layer.forward(planner_inputs)
                u_opt = final_values["control_variables"].view(-1, 12, 2)
                ego_traj = kinematic_model(u_opt, ego[:, -1], dt=0.4)

                plan = ego_traj[:, :, :3]   # x, y, theta
                speed = ego_traj[:, :, 3]   # v

                imitation_loss = F.smooth_l1_loss(plan[:, :, :2], ground_truth[:, 0, :, :2], reduction='sum')

                plan_cost = info.last_err.mean() if hasattr(info, "last_err") else 0

                loss = (base_loss + args.lambda_imitation * imitation_loss + args.lambda_cost * plan_cost)

                # ====================
                """Without Planning"""
                # ====================

            else:
                # Use the most likely prediction for metrics (no planner)
                prediction = predictions[:, 0]  # (B, N, T, 2)
                plan = plan_trajs[:, 0]        # (B, T, 3)

                # Imitación sobre plan directo del VAE
                imitation_loss = F.smooth_l1_loss(plan[:, :, :2], ground_truth[:, 0, :, :2],  reduction='sum')

                loss = (base_loss + args.lambda_imitation * imitation_loss)

            # ==================
            """Predictor DIPP"""
            # ==================
        else:
        # ===================
            """if use_map"""
        # ===================
            if map_segments is None:
                plans, predictions, scores, cost_function_weights = predictor(ego, neighbors)
            else:
                plans, predictions, scores, cost_function_weights = predictor(ego, neighbors, map_segments, map_mask)


            plan_trajs = torch.stack([kinematic_model(plans[:, i], ego[:, -1])[:, :, :2] for i in range(NUM_MODES)], dim=1)

            # ego_in_pred_loss=False cuando use_planning: el ego se supervisa via imitation_loss sobre plan optimizado
            _, pred_loss, score_loss, best_mode = MFMA_loss(plan_trajs, predictions, scores, ground_truth, weights,
                                                            ego_in_pred_loss=not use_planning)
            
            # imitacion: ego del modo ganador vs gt — suma
            best_plan = plan_trajs[torch.arange(plan_trajs.shape[0], device=plan_trajs.device), best_mode]
            imitation_loss = F.smooth_l1_loss(best_plan[:, :, :2], ground_truth[:, 0, :, :2], reduction='sum')

            # sin planning: loss base, cost_weights NO se usan aqui
            base_loss = (args.lambda_pred * pred_loss + args.lambda_score * score_loss)
            # loss = args.lambda_pred * pred_loss + args.lambda_score * score_loss + args.lambda_imitation * imitation_loss

            

            # ==================
            """With Planning"""
            # ==================
            if use_planning:
                # ======================================================================
                if batch_idx == 0:
                    print_cost_weights(cost_function_weights, args.use_map)
                # =======================================================================

                plan, prediction = select_future(plans, predictions, scores, best_mode)

                w = torch.nan_to_num(
                cost_function_weights,
                nan=1.0,
                posinf=20.0,
                neginf=1e-2,
                )

                w = torch.clamp(w, min=1e-2, max=20.0)

                gt_ego = ground_truth[:, 0, :, :2]
                planner_inputs = {
                    "control_variables": plan.view(ego.shape[0], 24),
                    "predictions": prediction,
                    "current_state": current_state,
                    "gt_trajectory": gt_ego,

                    "w_acc":          w[:, 0].unsqueeze(1),
                    "w_jerk":         w[:, 1].unsqueeze(1),
                    "w_omega":        w[:, 2].unsqueeze(1),
                    "w_omega_change": w[:, 3].unsqueeze(1),
                    "w_collision":    w[:, 4].unsqueeze(1),
                    "w_speed_limit":  w[:, 5].unsqueeze(1),
                    "w_endpoint_goal": w[:, 6].unsqueeze(1),}
                
                if getattr(planner, "use_map", False):
                    if map_segments is None or map_mask is None:
                        raise ValueError("planner.use_map=True requiere map_segments y map_mask")

                    if w.shape[1] < 8:
                        raise ValueError(
                            f"El planner con mapa requiere 8 pesos, pero la red produjo {w.shape[1]}."
                        )

                    planner_inputs["map_segments"] = map_segments.to(
                        device=plan.device,
                        dtype=plan.dtype
                    )

                    planner_inputs["map_mask"] = map_mask.to(
                        device=plan.device,
                        dtype=plan.dtype
                    )

                    planner_inputs["w_obstacle"] = w[:, 7].unsqueeze(1)

                planner_inputs = add_map_inputs_to_planner(
                    planner_inputs=planner_inputs,
                    planner=planner,
                    map_segments=map_segments,
                    map_mask=map_mask,
                    batch_size=ego.shape[0],
                    device=ego.device,
                    dtype=plan.dtype,
                )
                final_values, info = planner.layer.forward(planner_inputs)
                u_opt = final_values["control_variables"].view(-1, 12, 2)
                ego_traj = kinematic_model(u_opt, ego[:, -1], dt=0.4)

                plan = ego_traj[:, :, :3]   # x, y, theta
                speed = ego_traj[:, :, 3]   # v

                imitation_loss = F.smooth_l1_loss(plan[:, :, :2], ground_truth[:, 0, :, :2], reduction='sum')

                if hasattr(info, "last_err") and info.last_err is not None:
                    plan_cost = info.last_err.mean()
                else:
                    plan_cost = torch.tensor(0.0, device=ego.device, dtype=plan.dtype)

                # loss = (
                #     args.lambda_pred * pred_loss
                #     + args.lambda_score * score_loss
                #     + args.lambda_imitation * imitation_loss
                #     + args.lambda_cost * (cost_reg + w_col * plan_cost)
                # )
                loss = ( base_loss
                    + args.lambda_imitation * imitation_loss
                    + args.lambda_cost * plan_cost)

            else:
                # ====================
                """Without Planning"""
                # ====================

                plan, prediction = select_future(plan_trajs, predictions, scores, best_mode)

                loss = (base_loss + args.lambda_imitation * imitation_loss)

        # Backpropagation
        loss.backward()
        nn.utils.clip_grad_norm_(predictor.parameters(),  args.grad_clip)
        optimizer.step()
    
        # metrics
        metrics = motion_metrics(plan, prediction, ground_truth, weights)
        epoch_metrics.append(metrics)
        epoch_loss.append(loss.item())

        # progress
        current += batch[0].shape[0]
        sys.stdout.write(
            
            f"\rTrain Progress: [{current:>6d}/{size:>6d}]  "
            f"Loss: {np.mean(epoch_loss):>.4f}  {(time.time()-start_time)/current:>.4f}s/sample"
        )
        sys.stdout.flush()

    epoch_metrics = np.array(epoch_metrics)
    ego_ADE, ego_FDE = np.mean(epoch_metrics[:, 0]), np.mean(epoch_metrics[:, 1])
    neighbor_ADE, neighbor_FDE = np.mean(epoch_metrics[:, 2]), np.mean(epoch_metrics[:, 3])
    epoch_metrics = [ego_ADE, ego_FDE, neighbor_ADE, neighbor_FDE]

    logging.info(
        f"\nego_ADE: {ego_ADE:.4f}, ego_FDE: {ego_FDE:.4f}, "
        f"neighbor_ADE: {neighbor_ADE:.4f}, neighbor_FDE: {neighbor_FDE:.4f}"
    )


    return np.mean(epoch_loss), epoch_metrics

def train_epoch_prediction(
    data_loader,
    predictor,
    optimizer
):
    predictor.train()

    epoch_loss = []
    epoch_metrics = []

    current = 0
    size = len(data_loader.dataset)
    start_time = time.time()

    for batch_idx, batch in enumerate(data_loader):

        agents = batch[0].to(args.device)
        future = batch[1].to(args.device)
        agent_mask = batch[2].to(args.device)

        optimizer.zero_grad()

        if args.predictor == "PredictorVAE":

            outputs = predictor(
                agents,
                future,
                agent_mask=agent_mask,
            )

            predictions, mu, logvar, prior_mu, prior_logvar = outputs

            loss, metrics = prediction_vae_loss(
                predictions,
                future,
                agent_mask,
                mu,
                logvar,
                prior_mu,
                prior_logvar,
                beta=args.beta_kl,
            )

        else:

            predictions, scores = predictor(
                agents,
                agent_mask=agent_mask,
            )

            loss, metrics = prediction_mfma_loss(
                predictions,
                scores,
                future,
                agent_mask,
            )


        loss.backward()

        nn.utils.clip_grad_norm_(
            predictor.parameters(),
            args.grad_clip,
        )

        optimizer.step()

        epoch_loss.append(loss.item())
        epoch_metrics.append(metrics)

        current += agents.shape[0]

        sys.stdout.write(
            f"\rTrain Prediction: "
            f"[{current:>6d}/{size:>6d}] "
            f"Loss: {np.mean(epoch_loss):.4f}"
        )

        sys.stdout.flush()

    

    print()   # <-- AGREGA ESTO

    return (
        np.mean(epoch_loss),
        average_prediction_metrics(epoch_metrics)
    )

def train_epoch_vanilla(
    data_loader,
    predictor,
    planner,
    optimizer,
    use_planning,
):
    predictor.train()

    epoch_loss = []
    epoch_ADE = []
    epoch_FDE = []

    current = 0
    size = len(data_loader.dataset)
    start_time = time.time()

    for batch_idx, batch in enumerate(data_loader):

        ego = batch[0].to(args.device)
        neighbors = batch[1].to(args.device)
        ground_truth = batch[2].to(args.device)

        map_segments = None
        map_mask = None

        if len(batch) >= 5:
            map_segments = batch[3].to(args.device)
            map_mask = batch[4].to(args.device)

        optimizer.zero_grad()

        gt_ego = ground_truth[:, 0, :, :2]

        current_state = torch.cat(
            [
                ego.unsqueeze(1),
                neighbors[..., :-1],
            ],
            dim=1,
        )[:, :, -1]

        # =====================================================
        # PredictorVAE
        # =====================================================

        if args.predictor == "PredictorVAE":

            if map_segments is None:
                outputs = predictor(
                    ego,
                    neighbors,
                    ground_truth,
                )
            else:
                outputs = predictor(
                    ego,
                    neighbors,
                    ground_truth,
                    map_segments,
                    map_mask,
                )

            (
                plans,
                cost_function_weights,
                mu,
                logvar,
                prior_mu,
                prior_logvar,
            ) = outputs

            # (B,1,T,2) controles -> trayectoria
            plan_traj = kinematic_model(
                plans[:, 0],
                ego[:, -1],
            )[:, :, :2]

            # KL
            if args.use_prior:

                kl_loss = kl_gaussian_loss(
                    mu,
                    logvar,
                    prior_mu,
                    prior_logvar,
                )

            else:

                kl_loss = kl_gaussian_loss(
                    mu,
                    logvar,
                )

            imitation_loss = F.smooth_l1_loss(
                plan_traj,
                gt_ego,
                reduction="sum",
            )

            base_loss = (
                args.lambda_imitation * imitation_loss
                + args.beta_kl * kl_loss
            )

            # El planner vanilla lo conectaremos
            # después de adaptar planner.py
            if use_planning:

                if batch_idx == 0:
                    print_cost_weights(
                        cost_function_weights,
                        args.use_map,
                    )

                plan_controls = plans[:, 0]

                w = torch.nan_to_num(
                    cost_function_weights,
                    nan=1.0,
                    posinf=20.0,
                    neginf=1e-2,
                )

                w = torch.clamp(
                    w,
                    min=1e-2,
                    max=20.0,
                )

                planner_inputs = {
                    "control_variables":
                        plan_controls.view(
                            ego.shape[0],
                            -1,
                        ),

                    "current_state":
                        current_state,

                    "gt_trajectory":
                        gt_ego,

                    "w_acc":
                        w[:, 0].unsqueeze(1),

                    "w_jerk":
                        w[:, 1].unsqueeze(1),

                    "w_omega":
                        w[:, 2].unsqueeze(1),

                    "w_omega_change":
                        w[:, 3].unsqueeze(1),

                    # w[:,4] = collision
                    # NO se usa en Vanilla

                    "w_speed_limit":
                        w[:, 5].unsqueeze(1),

                    "w_endpoint_goal":
                        w[:, 6].unsqueeze(1),
                }

                if getattr(planner, "use_map", False):

                    if map_segments is None or map_mask is None:
                        raise ValueError(
                            "planner.use_map=True requiere "
                            "map_segments y map_mask"
                        )

                    planner_inputs["map_segments"] = (
                        map_segments.to(
                            device=plan_controls.device,
                            dtype=plan_controls.dtype,
                        )
                    )

                    planner_inputs["map_mask"] = (
                        map_mask.to(
                            device=plan_controls.device,
                            dtype=plan_controls.dtype,
                        )
                    )

                    planner_inputs["w_obstacle"] = (
                        w[:, 7].unsqueeze(1)
                    )

                final_values, info = planner.layer.forward(
                    planner_inputs
                )

                u_opt = final_values[
                    "control_variables"
                ].view(
                    -1,
                    12,
                    2,
                )

                ego_traj = kinematic_model(
                    u_opt,
                    ego[:, -1],
                    dt=0.4,
                )

                plan = ego_traj[:, :, :2]

                imitation_loss = F.smooth_l1_loss(
                    plan,
                    gt_ego,
                    reduction="sum",
                )

                if (
                    hasattr(info, "last_err")
                    and info.last_err is not None
                ):
                    plan_cost = info.last_err.mean()
                else:
                    plan_cost = torch.tensor(
                        0.0,
                        device=ego.device,
                        dtype=plan.dtype,
                    )

                loss = (
                    args.beta_kl * kl_loss
                    + args.lambda_imitation * imitation_loss
                    + args.lambda_cost * plan_cost
                )

            else:

                plan = plan_traj

                loss = (
                    args.lambda_imitation * imitation_loss
                    + args.beta_kl * kl_loss
                )

        # =====================================================
        # Predictor normal
        # =====================================================

        else:

            if map_segments is None:
                plans, scores, cost_function_weights = predictor(
                    ego,
                    neighbors,
                )
            else:
                plans, scores, cost_function_weights = predictor(
                    ego,
                    neighbors,
                    map_segments,
                    map_mask,
                )

            # plans:
            # (B,M,T,2)

            M = plans.shape[1]

            plan_trajs = torch.stack(
                [
                    kinematic_model(
                        plans[:, m],
                        ego[:, -1],
                    )[:, :, :2]
                    for m in range(M)
                ],
                dim=1,
            )
            # (B,M,T,2)

            # =================================================
            # Best mode SOLO respecto al ego
            # =================================================

            gt_expanded = gt_ego[:, None].expand(
                -1,
                M,
                -1,
                -1,
            )

            mode_error = F.smooth_l1_loss(
                plan_trajs,
                gt_expanded,
                reduction="none",
            ).sum(dim=-1).mean(dim=-1)
            # (B,M)

            best_mode = mode_error.argmin(dim=1)
            # (B,)

            batch_ids = torch.arange(
                ego.shape[0],
                device=ego.device,
            )

            best_plan = plan_trajs[
                batch_ids,
                best_mode,
            ]

            imitation_loss = F.smooth_l1_loss(
                best_plan,
                gt_ego,
                reduction="sum",
            )

            score_loss = F.cross_entropy(
                scores,
                best_mode,
            )

            base_loss = (
                args.lambda_imitation * imitation_loss
                + args.lambda_score * score_loss
            )

            # Igual: conectaremos Theseus después de
            # modificar planner.py
            if use_planning:

                if batch_idx == 0:
                    print_cost_weights(
                        cost_function_weights,
                        args.use_map,
                    )

                plan_controls = plans[
                    batch_ids,
                    best_mode,
                ]

                w = torch.nan_to_num(
                    cost_function_weights,
                    nan=1.0,
                    posinf=20.0,
                    neginf=1e-2,
                )

                w = torch.clamp(
                    w,
                    min=1e-2,
                    max=20.0,
                )

                planner_inputs = {
                    "control_variables":
                        plan_controls.view(
                            ego.shape[0],
                            -1,
                        ),

                    "current_state":
                        current_state,

                    "gt_trajectory":
                        gt_ego,

                    "w_acc":
                        w[:, 0].unsqueeze(1),

                    "w_jerk":
                        w[:, 1].unsqueeze(1),

                    "w_omega":
                        w[:, 2].unsqueeze(1),

                    "w_omega_change":
                        w[:, 3].unsqueeze(1),

                    # w[:,4] = collision
                    # NO se usa en Vanilla

                    "w_speed_limit":
                        w[:, 5].unsqueeze(1),

                    "w_endpoint_goal":
                        w[:, 6].unsqueeze(1),
                }

                if getattr(planner, "use_map", False):

                    if map_segments is None or map_mask is None:
                        raise ValueError(
                            "planner.use_map=True requiere "
                            "map_segments y map_mask"
                        )

                    planner_inputs["map_segments"] = (
                        map_segments.to(
                            device=plan_controls.device,
                            dtype=plan_controls.dtype,
                        )
                    )

                    planner_inputs["map_mask"] = (
                        map_mask.to(
                            device=plan_controls.device,
                            dtype=plan_controls.dtype,
                        )
                    )

                    planner_inputs["w_obstacle"] = (
                        w[:, 7].unsqueeze(1)
                    )

                final_values, info = planner.layer.forward(
                    planner_inputs
                )

                u_opt = final_values[
                    "control_variables"
                ].view(
                    -1,
                    12,
                    2,
                )

                ego_traj = kinematic_model(
                    u_opt,
                    ego[:, -1],
                    dt=0.4,
                )

                plan = ego_traj[:, :, :2]

                imitation_loss = F.smooth_l1_loss(
                    plan,
                    gt_ego,
                    reduction="sum",
                )

                if (
                    hasattr(info, "last_err")
                    and info.last_err is not None
                ):
                    plan_cost = info.last_err.mean()
                else:
                    plan_cost = torch.tensor(
                        0.0,
                        device=ego.device,
                        dtype=plan.dtype,
                    )

                loss = (
                    args.lambda_score * score_loss
                    + args.lambda_imitation * imitation_loss
                    + args.lambda_cost * plan_cost
                )

            else:

                plan = best_plan

                loss = (
                    args.lambda_score * score_loss
                    + args.lambda_imitation * imitation_loss
                )

        # =====================================================
        # Backprop
        # =====================================================

        loss.backward()

        nn.utils.clip_grad_norm_(
            predictor.parameters(),
            args.grad_clip,
        )

        optimizer.step()

        # =====================================================
        # Ego metrics
        # =====================================================

        dist = torch.norm(
            plan - gt_ego,
            dim=-1,
        )

        ADE = dist.mean(dim=1).mean().item()
        FDE = dist[:, -1].mean().item()

        epoch_ADE.append(ADE)
        epoch_FDE.append(FDE)
        epoch_loss.append(loss.item())

        current += ego.shape[0]

        sys.stdout.write(
            f"\rTrain Vanilla: "
            f"[{current:>6d}/{size:>6d}] "
            f"Loss: {np.mean(epoch_loss):.4f} "
            f"{(time.time()-start_time)/current:.4f}s/sample"
        )

        sys.stdout.flush()

    print()

    metrics = {
        "ADE": np.mean(epoch_ADE),
        "FDE": np.mean(epoch_FDE),
    }

    return np.mean(epoch_loss), metrics

def valid_epoch_joint(data_loader, predictor, planner, use_planning):
    epoch_loss = []
    epoch_metrics = []
    val_minades = []
    val_minfdes = []
    val_jades = []
    val_jfdes = []
    val_cr_jades = []
    current = 0
    size = len(data_loader.dataset)
    predictor.eval()
    start_time = time.time()

    for batch in data_loader:

        ego = batch[0].to(args.device)
        neighbors = batch[1].to(args.device)
        ground_truth = batch[2].to(args.device)
        map_segments = None
        map_mask     = None
        if len(batch) >= 5:
            map_segments = batch[3].to(args.device)  # (B,M,4)
            map_mask     = batch[4].to(args.device)  # (B,M)

        current_state = torch.cat([ego.unsqueeze(1), neighbors[..., :-1]], dim=1)[:, :, -1]
        weights = torch.ne(ground_truth[:, 1:, :, :2], 0)

       
        with torch.no_grad():

             """ =========================
             PREDICTOR VAE VALIDATION
             ============================= """ 

             if args.predictor == "PredictorVAE":
                if map_segments is None:
                    plans, predictions, cost_function_weights, mu, logvar, priori_mu, priori_logvar = predictor(
                        ego, neighbors, ground_truth
                    )
                else:
                    plans, predictions, cost_function_weights, mu, logvar, priori_mu, priori_logvar = predictor(
                        ego, neighbors, ground_truth, map_segments, map_mask
    )

                plan_trajs = torch.stack([kinematic_model(plans[:, i], ego[:, -1])[:, :, :3] for i in range(1)], dim=1)
                
                if args.use_prior:
                     _, pred_loss, kl_loss = VAE_loss(plan_trajs, predictions, ground_truth, weights, mu, logvar, ego_in_pred_loss=not use_planning, beta=args.beta_kl, prior_mu=priori_mu, prior_logvar=priori_logvar)
                else:
                     _, pred_loss, kl_loss = VAE_loss(plan_trajs, predictions, ground_truth, weights, mu, logvar, ego_in_pred_loss=not use_planning, beta=args.beta_kl)

                best_plan = plan_trajs.squeeze(1)

                base_loss = (args.lambda_pred * pred_loss + args.lambda_score * kl_loss)

    
                # =========================================================
                # MULTIMODAL VALIDATION FROM PRIOR
                # =========================================================

                if map_segments is None:
                    vae_outputs = predictor.inference(
                        ego,
                        neighbors,
                        num_samples=args.val_num_samples,
                        prior="learned" if args.use_prior else "fixed",
                        return_attn=False,
                    )
                else:
                    vae_outputs = predictor.inference(
                        ego,
                        neighbors,
                        map_segments=map_segments,
                        map_mask=map_mask,
                        num_samples=args.val_num_samples,
                        prior="learned" if args.use_prior else "fixed",
                        return_attn=False,
                    )
                # =========================================================
                # Extraer las K predicciones
                # =========================================================

                plans_all, predictions_all, cost_weights_inf, z = vae_outputs
                multi_metrics = compute_multimodal_pedestrian_metrics(
                    predictions_all,
                    ground_truth,
                    collision_threshold=args.ped_collision_threshold,
                )

                val_minades.extend(
                    multi_metrics["minADE"].detach().cpu().tolist()
                )

                val_minfdes.extend(
                    multi_metrics["minFDE"].detach().cpu().tolist()
                )

                val_jades.extend(
                    multi_metrics["JADE"].detach().cpu().tolist()
                )

                val_jfdes.extend(
                    multi_metrics["JFDE"].detach().cpu().tolist()
                )

                val_cr_jades.extend(
                    multi_metrics["CR_JADE"].detach().cpu().tolist()
                )

            
                """ =========================
                      WITH PLANNING
                ============================= """ 
                if use_planning:

                    plan = plans[:, 0]  # (B, T, 2)
                    prediction = predictions[:, 0]

                    w = torch.nan_to_num(
                        cost_function_weights,
                        nan=1.0,
                        posinf=20.0,
                        neginf=1e-2,
                    )

                    w = torch.clamp(w, min=1e-2, max=20.0)

                    gt_ego = ground_truth[:, 0, :, :2]
                    planner_inputs = {
                        "control_variables": plan.view(ego.shape[0], 24),
                        "predictions": prediction,
                        "current_state": current_state,
                        "gt_trajectory": gt_ego,

                        "w_acc":          w[:, 0].unsqueeze(1),
                        "w_jerk":         w[:, 1].unsqueeze(1),
                        "w_omega":        w[:, 2].unsqueeze(1),
                        "w_omega_change": w[:, 3].unsqueeze(1),
                        "w_collision":    w[:, 4].unsqueeze(1),
                        "w_speed_limit":  w[:, 5].unsqueeze(1),
                        "w_endpoint_goal": w[:, 6].unsqueeze(1),}
                    
                    if getattr(planner, "use_map", False):
                        if map_segments is None or map_mask is None:
                            raise ValueError("planner.use_map=True requiere map_segments y map_mask")

                        if w.shape[1] < 8:
                            raise ValueError(
                                f"El planner con mapa requiere 8 pesos, pero la red produjo {w.shape[1]}."
                            )

                        planner_inputs["map_segments"] = map_segments.to(
                            device=plan.device,
                            dtype=plan.dtype
                        )

                        planner_inputs["map_mask"] = map_mask.to(
                            device=plan.device,
                            dtype=plan.dtype
                        )

                        planner_inputs["w_obstacle"] = w[:, 7].unsqueeze(1)
                    
                    planner_inputs = add_map_inputs_to_planner(
                        planner_inputs=planner_inputs,
                        planner=planner,
                        map_segments=map_segments,
                        map_mask=map_mask,
                        batch_size=ego.shape[0],
                        device=ego.device,
                        dtype=plan.dtype,
                    )

                    final_values, info = planner.layer.forward(planner_inputs)
                    u_opt = final_values["control_variables"].view(-1, 12, 2)
                    ego_traj = kinematic_model(u_opt, ego[:, -1], dt=0.4)

                    plan = ego_traj[:, :, :3]   # x, y, theta
                    speed = ego_traj[:, :, 3]   # v

                    if hasattr(info, "last_err") and info.last_err is not None:
                        plan_cost = info.last_err.mean()
                    else:
                        plan_cost = torch.tensor(0.0, device=ego.device, dtype=plan.dtype)

                    imitation_loss = F.smooth_l1_loss(plan[:, :, :2], ground_truth[:, 0, :, :2], reduction='sum')

                    # loss = (base_loss + args.lambda_imitation * imitation_loss + args.lambda_cost * (cost_reg + w_col * plan_cost))

                    loss = (base_loss + args.lambda_imitation * imitation_loss + args.lambda_cost * plan_cost)
                
                else:
                    """ =========================
                            WITHOUT PLANNING
                    ============================= """ 
                    plan = best_plan
                    prediction = predictions[:,0] 

                    imitation_loss = F.smooth_l1_loss(plan[:, :, :2], ground_truth[:, 0, :, :2],  reduction='sum')

                    loss = (base_loss + args.lambda_imitation * imitation_loss)
            
             else:
                """ =========================
                    PREDICTOR VALIDATION
                ============================= """ 

                if args.use_map:
                
                    plans, predictions, scores, cost_function_weights = predictor(ego, neighbors, map_segments=map_segments, map_mask=map_mask)
                else:
                    plans, predictions, scores, cost_function_weights = predictor(ego, neighbors)

                multi_metrics = compute_multimodal_pedestrian_metrics(
                    predictions,
                    ground_truth,
                    collision_threshold=args.ped_collision_threshold,
                )

                val_minades.extend(
                    multi_metrics["minADE"].detach().cpu().tolist()
                )

                val_minfdes.extend(
                    multi_metrics["minFDE"].detach().cpu().tolist()
                )

                val_jades.extend(
                    multi_metrics["JADE"].detach().cpu().tolist()
                )

                val_jfdes.extend(
                    multi_metrics["JFDE"].detach().cpu().tolist()
                )

                val_cr_jades.extend(
                    multi_metrics["CR_JADE"].detach().cpu().tolist()
                )

                plan_trajs = torch.stack([kinematic_model(plans[:, i], ego[:, -1])[:, :, :2] for i in range(NUM_MODES)], dim=1)

                # ego_in_pred_loss=False cuando use_planning: el ego se supervisa via imitation_loss sobre plan optimizado
                _, pred_loss, score_loss, best_mode = MFMA_loss(plan_trajs, predictions, scores, ground_truth, weights, ego_in_pred_loss=not use_planning)

                best_plan = plan_trajs[torch.arange(plan_trajs.shape[0], device=plan_trajs.device), best_mode]

                base_loss = (args.lambda_pred * pred_loss + args.lambda_score * score_loss)
                


                """ =========================
                      WITH PLANNING
                ============================= """ 
                if use_planning:
                       # selecciona el modo ganador para iniciar el optimizador
                    plan, prediction = select_future(plans, predictions, scores, best_mode)

                    
                    w = torch.nan_to_num(
                    cost_function_weights,
                    nan=1.0,
                    posinf=20.0,
                    neginf=1e-2,
                    )

                    w = torch.clamp(w, min=1e-2, max=20.0)
                    gt_ego = ground_truth[:, 0, :, :2]
                    planner_inputs = {
                        "control_variables": plan.view(ego.shape[0], 24),
                        "predictions": prediction,
                        "current_state": current_state,
                        "gt_trajectory": gt_ego,

                        "w_acc":          w[:, 0].unsqueeze(1),
                        "w_jerk":         w[:, 1].unsqueeze(1),
                        "w_omega":        w[:, 2].unsqueeze(1),
                        "w_omega_change": w[:, 3].unsqueeze(1),
                        "w_collision":    w[:, 4].unsqueeze(1),
                        "w_speed_limit":  w[:, 5].unsqueeze(1),
                        "w_endpoint_goal": w[:, 6].unsqueeze(1),}
                    
                    if getattr(planner, "use_map", False):
                        if map_segments is None or map_mask is None:
                            raise ValueError("planner.use_map=True requiere map_segments y map_mask")

                        if w.shape[1] < 8:
                            raise ValueError(
                                f"El planner con mapa requiere 8 pesos, pero la red produjo {w.shape[1]}."
                            )

                        planner_inputs["map_segments"] = map_segments.to(
                            device=plan.device,
                            dtype=plan.dtype
                        )

                        planner_inputs["map_mask"] = map_mask.to(
                            device=plan.device,
                            dtype=plan.dtype
                        )

                        planner_inputs["w_obstacle"] = w[:, 7].unsqueeze(1)
                    
                    planner_inputs = add_map_inputs_to_planner(
                        planner_inputs=planner_inputs,
                        planner=planner,
                        map_segments=map_segments,
                        map_mask=map_mask,
                        batch_size=ego.shape[0],
                        device=ego.device,
                        dtype=plan.dtype,
                    )

                    final_values, info = planner.layer.forward(planner_inputs)
                    u_opt = final_values["control_variables"].view(-1, 12, 2)
                    ego_traj = kinematic_model(u_opt, ego[:, -1], dt=0.4)

                    plan = ego_traj[:, :, :3]   # x, y, theta
                    speed = ego_traj[:, :, 3]   # v

                    plan_cost = info.last_err.mean() if hasattr(info, "last_err") else 0

                    imitation_loss = F.smooth_l1_loss(plan[:, :, :2], ground_truth[:, 0, :, :2], reduction='sum')

                    loss = (base_loss + args.lambda_imitation * imitation_loss + args.lambda_cost * plan_cost)
                else:
                    """ =========================
                              WITHOUT PLANNING
                    ============================= """ 

                    plan, prediction = select_future(plan_trajs, predictions, scores, best_mode)
                    imitation_loss = F.smooth_l1_loss(plan[:, :, :2], ground_truth[:, 0, :, :2],  reduction='sum')

                    loss = (base_loss + args.lambda_imitation * imitation_loss)

        metrics = motion_metrics(plan, prediction, ground_truth, weights)
        epoch_metrics.append(metrics)
        epoch_loss.append(loss.item())

        current += batch[0].shape[0]
        sys.stdout.write(
            f"\rValid Progress: [{current:>6d}/{size:>6d}]  "
            f"Loss: {np.mean(epoch_loss):>.4f}  {(time.time()-start_time)/current:>.4f}s/sample"
        )
        sys.stdout.flush()

    epoch_metrics = np.array(epoch_metrics)
    ego_ADE, ego_FDE = np.mean(epoch_metrics[:, 0]), np.mean(epoch_metrics[:, 1])
    neighbor_ADE, neighbor_FDE = np.mean(epoch_metrics[:, 2]), np.mean(epoch_metrics[:, 3])
    val_minADE = np.mean(val_minades) if val_minades else 0.0
    val_minFDE = np.mean(val_minfdes) if val_minfdes else 0.0
    val_JADE = np.mean(val_jades) if val_jades else 0.0
    val_JFDE = np.mean(val_jfdes) if val_jfdes else 0.0
    val_CR_JADE = np.mean(val_cr_jades) if val_cr_jades else 0.0

    epoch_metrics = {
        "ego_ADE": ego_ADE,
        "ego_FDE": ego_FDE,
        "neighbor_ADE": neighbor_ADE,
        "neighbor_FDE": neighbor_FDE,

        "minADE": val_minADE,
        "minFDE": val_minFDE,
        "JADE": val_JADE,
        "JFDE": val_JFDE,
        "CR_JADE": val_CR_JADE,
    }

    logging.info(
        f"\nValidation:"
        f"\n  Ego ADE:      {ego_ADE:.4f}"
        f"\n  Ego FDE:      {ego_FDE:.4f}"
        f"\n  Neighbor ADE: {neighbor_ADE:.4f}"
        f"\n  Neighbor FDE: {neighbor_FDE:.4f}"
    )

    logging.info(
        f"Multimodal @{args.val_num_samples}:"
        f"\n  minADE:       {val_minADE:.4f}"
        f"\n  minFDE:       {val_minFDE:.4f}"
        f"\n  JADE:         {val_JADE:.4f}"
        f"\n  JFDE:         {val_JFDE:.4f}"
        f"\n  CR@minJADE:   {val_CR_JADE:.4f} "
        f"({100.0 * val_CR_JADE:.2f}%)"
    )


    return np.mean(epoch_loss), epoch_metrics
@torch.no_grad()
def valid_epoch_prediction(
    data_loader,
    predictor,
):
    predictor.eval()

    epoch_loss = []
    epoch_metrics = []

    # =====================================================
    # Métricas individuales
    # =====================================================

    total_ADE = 0.0
    total_FDE = 0.0

    total_minADE = 0.0
    total_minFDE = 0.0
    total_agents = 0

    # =====================================================
    # Métricas conjuntas
    # =====================================================

    total_JADE = 0.0
    total_JFDE = 0.0
    total_CR = 0.0

    total_joint_scenes = 0
    total_collision_scenes = 0

    current = 0
    size = len(data_loader.dataset)

    # =====================================================
    # Validación
    # =====================================================

    for batch in data_loader:

        agents = batch[0].to(args.device)
        future = batch[1].to(args.device)
        agent_mask = batch[2].to(args.device)

        # =====================================================
        # 1. PredictorVAE
        # =====================================================

        if args.predictor == "PredictorVAE":

            # -----------------------------------------
            # Forward con posterior
            # q(z | past, future)
            # -----------------------------------------

            outputs = predictor(
                agents,
                future,
                agent_mask=agent_mask,
            )

            (
                predictions,
                mu,
                logvar,
                prior_mu,
                prior_logvar,
            ) = outputs

            loss, metrics = prediction_vae_loss(
                predictions,
                future,
                agent_mask,
                mu,
                logvar,
                prior_mu,
                prior_logvar,
                beta=args.beta_kl,
            )

            # -----------------------------------------
            # Inferencia real desde el prior
            # p(z | past)
            # -----------------------------------------

            predictions_all = predictor.inference_prediction(
                agents,
                agent_mask,
                num_samples=args.val_num_samples,
                prior=(
                    "learned"
                    if args.use_prior
                    else "fixed"
                ),
            )

            # (B, K, A, T, 2)

            scores = None

        # =====================================================
        # 2. Predictor estándar
        # =====================================================

        else:

            predictions_all, scores = predictor(
                agents,
                agent_mask=agent_mask,
            )

            loss, metrics = prediction_mfma_loss(
                predictions_all,
                scores,
                future,
                agent_mask,
            )

        # =====================================================
        # 3. Métricas individuales
        # =====================================================

        eval_metrics = prediction_multimodal_metrics(
            predictions_all,
            future,
            agent_mask,
            scores=scores,
        )

        total_minADE += eval_metrics["minADE_sum"]
        total_minFDE += eval_metrics["minFDE_sum"]

        total_agents += eval_metrics["num_agents"]

        # ADE/FDE seleccionado solo para Predictor.
        # PredictorVAE no tiene scores para seleccionar
        # una hipótesis durante la inferencia.

        if scores is not None:

            total_ADE += eval_metrics["ADE_sum"]
            total_FDE += eval_metrics["FDE_sum"]

        # =====================================================
        # 4. Métricas conjuntas
        # =====================================================

        B, K, A, T, _ = predictions_all.shape

        gt = future[..., :2]
        valid = agent_mask.bool()

        valid_count = valid.sum(dim=1)

        # -----------------------------------------
        # Errores por agente e hipótesis
        # -----------------------------------------

        dist = torch.norm(
            predictions_all - gt[:, None],
            dim=-1,
        )

        # (B, K, A, T)

        ade = dist.mean(dim=-1)
        fde = dist[..., -1]

        # (B, K, A)

        mask = valid[:, None, :].float()

        # -----------------------------------------
        # ADE/FDE conjuntos por hipótesis
        # -----------------------------------------

        joint_ade = (
            (ade * mask).sum(dim=-1)
            / valid_count[:, None].clamp_min(1)
        )

        joint_fde = (
            (fde * mask).sum(dim=-1)
            / valid_count[:, None].clamp_min(1)
        )

        # (B, K)

        # -----------------------------------------
        # JADE / JFDE
        # -----------------------------------------

        jade, jade_idx = joint_ade.min(dim=1)
        jfde = joint_fde.min(dim=1).values

        valid_scenes = valid_count > 0

        total_JADE += (
            jade[valid_scenes].sum().item()
        )

        total_JFDE += (
            jfde[valid_scenes].sum().item()
        )

        total_joint_scenes += (
            valid_scenes.sum().item()
        )

        # =====================================================
        # 5. CR@minJADE
        # =====================================================

        # Seleccionar la hipótesis que minimizó JADE.
        # Es una selección oracle utilizada únicamente
        # para evaluación.

        batch_indices = torch.arange(
            B,
            device=predictions_all.device,
        )

        pred_jade = predictions_all[
            batch_indices,
            jade_idx,
        ]

        # (B, A, T, 2)

        # -----------------------------------------
        # Distancias entre agentes
        # -----------------------------------------

        pair_dist = torch.norm(
            pred_jade[:, :, None]
            - pred_jade[:, None, :],
            dim=-1,
        )

        # (B, A, A, T)

        # -----------------------------------------
        # Pares válidos
        # -----------------------------------------

        valid_pairs = (
            valid[:, :, None]
            & valid[:, None, :]
        )

        eye = torch.eye(
            A,
            dtype=torch.bool,
            device=predictions_all.device,
        ).unsqueeze(0)

        valid_pairs = valid_pairs & ~eye

        # -----------------------------------------
        # Detectar colisiones
        # -----------------------------------------

        collisions = (
            (pair_dist < args.ped_collision_threshold)
            & valid_pairs[..., None]
        )

        collided_agents = (
            collisions.any(dim=-1)
            .any(dim=-1)
        )

        # -----------------------------------------
        # Collision Rate por escena
        # -----------------------------------------

        cr_scene = (
            collided_agents.float().sum(dim=1)
            / valid_count.clamp_min(1)
        )

        # Solo escenas con al menos dos agentes.

        collision_scenes = valid_count >= 2

        total_CR += (
            cr_scene[collision_scenes]
            .sum()
            .item()
        )

        total_collision_scenes += (
            collision_scenes.sum().item()
        )

        # =====================================================
        # 6. Registrar pérdidas del batch
        # =====================================================

        epoch_loss.append(loss.item())
        epoch_metrics.append(metrics)

        current += agents.shape[0]

        sys.stdout.write(
            f"\rValid Prediction: "
            f"[{current:>6d}/{size:>6d}] "
            f"Loss: {np.mean(epoch_loss):.4f}"
        )

        sys.stdout.flush()

    print()

    # =====================================================
    # 7. Promediar métricas de entrenamiento
    # =====================================================

    metrics = average_prediction_metrics(
        epoch_metrics
    )

    denom = max(total_agents, 1)

    # =====================================================
    # 8. Métricas compartidas
    # =====================================================

    metrics["minADE"] = total_minADE / denom
    metrics["minFDE"] = total_minFDE / denom

    metrics["JADE"] = (
        total_JADE / max(total_joint_scenes, 1)
    )

    metrics["JFDE"] = (
        total_JFDE / max(total_joint_scenes, 1)
    )

    metrics["CR_JADE"] = (
        total_CR / max(total_collision_scenes, 1)
    )

    metrics["num_modes"] = (
        args.val_num_samples
        if args.predictor == "PredictorVAE"
        else args.num_modes
    )

    # =====================================================
    # 9. Métricas específicas del Predictor
    # =====================================================

    if args.predictor == "Predictor":

        metrics["ADE"] = total_ADE / denom
        metrics["FDE"] = total_FDE / denom

    # Para PredictorVAE conservamos ADE/FDE del
    # posterior que proporciona prediction_vae_loss.
    # No son equivalentes al ADE/FDE seleccionado.

    # =====================================================
    # 10. Logging
    # =====================================================

    K = metrics["num_modes"]

    logging.info(
        "\n" + "=" * 55
    )

    logging.info(
        f"Prediction Validation | {args.predictor}"
    )

    logging.info(
        f"Number of hypotheses: {K}"
    )

    logging.info(
        f"Agents evaluated: {total_agents}"
    )

    logging.info(
        f"Joint scenes evaluated: {total_joint_scenes}"
    )

    if args.predictor == "PredictorVAE":

        logging.info(
            f"Posterior ADE: {metrics['ADE']:.4f} m"
        )

        logging.info(
            f"Posterior FDE: {metrics['FDE']:.4f} m"
        )

    else:

        logging.info(
            f"Selected ADE: {metrics['ADE']:.4f} m"
        )

        logging.info(
            f"Selected FDE: {metrics['FDE']:.4f} m"
        )

    logging.info(
        f"minADE@{K}: {metrics['minADE']:.4f} m"
    )

    logging.info(
        f"minFDE@{K}: {metrics['minFDE']:.4f} m"
    )

    logging.info(
        f"JADE@{K}: {metrics['JADE']:.4f} m"
    )

    logging.info(
        f"JFDE@{K}: {metrics['JFDE']:.4f} m"
    )

    logging.info(
        f"CR@minJADE: {metrics['CR_JADE']:.4f} "
        f"({100.0 * metrics['CR_JADE']:.2f}%)"
    )

    logging.info(
        "=" * 55
    )

    return np.mean(epoch_loss), metrics

def model_training():
    # Logging
    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_path   = os.path.join(script_dir, f"training_log/{args.name}/")
    os.makedirs(log_path, exist_ok=True)

    initLogging(log_file=os.path.join(log_path, "train.log"))

    logging.info("------------- {} -------------".format(args.name))
    logging.info("--- Use device: {}".format(args.device))
    logging.info("--- Batch size: {}".format(args.batch_size))
    logging.info("--- Learning rate: {}".format(args.learning_rate))
    logging.info("--- Using {}".format(args.predictor))
    logging.info("--- Use integrated planning module: {}".format(args.use_planning))

    # Set seed
    set_seed(args.seed)

    # Predictor o PredictorVAE
    if args.predictor == "PredictorVAE":
        predictor = PredictorVAE(
            12,
            predict_positions=args.predict_positions,
            use_prior=args.use_prior,
            use_map=args.use_map,
            contextual_cost_weights=args.contextual_cost_weights,
            task=args.task,
            pooling=args.vae_pooling,
        ).to(args.device)

    else:
        predictor = Predictor(
            12,
            predict_positions=args.predict_positions,
            use_map=args.use_map,
            contextual_cost_weights=args.contextual_cost_weights,
            task=args.task,
            num_modes=args.num_modes,
        ).to(args.device)

    # planner
    if args.use_planning and args.task != "prediction":
        # NOTE (Review MotionPlanner initialization)
        trajectory_len, feature_len = 12, 9
        planner = MotionPlanner(
            trajectory_len=trajectory_len,
            device=args.device,
            dt=0.4,
            max_speed=args.max_speed,
            use_map=args.use_map,
            map_max_segments=args.map_max_segments,
            obstacle_margin=args.obstacle_margin,
            kinematic_model=args.kinematic_model,
            use_pedestrian_cost=(
                args.task != "vanilla"
            ),
        )
    else:
        planner = None

    # ============================
    # Fine-tuning / Resume weights
    # ============================
    if args.finetune_from is not None:
        logging.info(f"--- Loading pretrained weights from: {args.finetune_from}")

        state_dict = torch.load(args.finetune_from, map_location=args.device)

        # Por compatibilidad con checkpoints guardados de distintas formas
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        missing, unexpected = predictor.load_state_dict(state_dict, strict=False)

        logging.info(f"--- Fine-tune loaded.")
        logging.info(f"--- Missing keys: {missing}")
        logging.info(f"--- Unexpected keys: {unexpected}")

    # optimizer
    optimizer = optim.Adam(predictor.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.scheduler_step,
        gamma=args.scheduler_gamma,
    )

    # Hyperparameters
    train_epochs = args.train_epochs
    batch_size   = args.batch_size

    if args.task == "prediction":

        train_set = PredictionData(
            args.train_set
        )

        valid_set = PredictionData(
            args.valid_set
        )

    else:

        train_set = DrivingData(
            args.train_set,
            ego_frame=True,
            use_map=args.use_map,
            map_root=args.map_root,
            map_radius=args.map_radius,
            map_max_segments=args.map_max_segments,
            prefilter_margin=args.map_prefilter_margin,
            dataset=args.dataset,
        )

        valid_set = DrivingData(
            args.valid_set,
            ego_frame=True,
            use_map=args.use_map,
            map_root=args.map_root,
            map_radius=args.map_radius,
            map_max_segments=args.map_max_segments,
            prefilter_margin=args.map_prefilter_margin,
            dataset=args.dataset,
        )

    # DataLoaders
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    valid_loader = DataLoader(valid_set, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    logging.info("--- Dataset Prepared: {} train data, {} validation data\n".format(len(train_set), len(valid_set)))
    logging.info(f"--- Use map: {args.use_map}")
    if args.use_map:
        logging.info(f"--- map_root: {args.map_root}, R={args.map_radius}, max_segments={args.map_max_segments}")

    # train loop
    for epoch in range(train_epochs):

        logging.info("")
        logging.info("=" * 60)
        logging.info(f"EPOCH {epoch + 1}/{train_epochs}")
        logging.info("=" * 60)

        # With a planner, pretrain predictor sin planning
        use_planning_now = args.use_planning
        if planner is not None:
            use_planning_now = (epoch >= args.pretrain_epochs)

        if args.task == "prediction":

            train_loss, train_metrics = train_epoch_prediction(
                train_loader,
                predictor,
                optimizer,
            )

            val_loss, val_metrics = valid_epoch_prediction(
                valid_loader,
                predictor,
            )

        elif args.task == "vanilla":

            train_loss, train_metrics = train_epoch_vanilla(
                train_loader,
                predictor,
                planner,
                optimizer,
                use_planning_now,
            )

            val_loss, val_metrics = valid_epoch_vanilla(
                valid_loader,
                predictor,
                planner,
                use_planning_now,
            )

        else:

            train_loss, train_metrics = train_epoch_joint(
                train_loader,
                predictor,
                planner,
                optimizer,
                use_planning_now,
            )

            val_loss, val_metrics = valid_epoch_joint(
                valid_loader,
                predictor,
                planner,
                use_planning_now,
            )

        scheduler.step()

        """wandb"""

        # =====================================================
        # WANDB - PREDICTION
        # =====================================================

        # Número de hipótesis de validación
        K = (
            args.val_num_samples
            if args.predictor == "PredictorVAE"
            else args.num_modes
        )


        if args.task == "prediction":


            log = {
                "epoch": epoch + 1,

                # Pérdidas
                "train/loss": train_loss,
                "val/loss": val_loss,

                # Learning rate
                "lr": optimizer.param_groups[0]["lr"],

                # Métricas multimodales de validación
                "val/minADE@{}".format(K): val_metrics["minADE"],
                "val/minFDE@{}".format(K): val_metrics["minFDE"],

                "val/JADE@{}".format(K): val_metrics["JADE"],
                "val/JFDE@{}".format(K): val_metrics["JFDE"],

                "val/CR@minJADE": val_metrics["CR_JADE"],
            }

            # =====================================================
            # Predictor estándar
            # =====================================================

            if args.predictor == "Predictor":

                log["train/ADE"] = train_metrics["ADE"]
                log["train/FDE"] = train_metrics["FDE"]

                log["val/ADE"] = val_metrics["ADE"]
                log["val/FDE"] = val_metrics["FDE"]

            # =====================================================
            # PredictorVAE
            # =====================================================

            elif args.predictor == "PredictorVAE":

                # Métricas calculadas con el posterior.
                # No equivalen a las métricas de inferencia
                # obtenidas desde el prior.

                log["train/posterior_ADE"] = train_metrics["ADE"]
                log["train/posterior_FDE"] = train_metrics["FDE"]

                log["val/posterior_ADE"] = val_metrics["ADE"]
                log["val/posterior_FDE"] = val_metrics["FDE"]

            # =====================================================
            # Componentes de la pérdida
            # =====================================================

            if "pred_loss" in train_metrics:

                log["train/pred_loss"] = (
                    train_metrics["pred_loss"]
                )

            if "score_loss" in train_metrics:

                log["train/score_loss"] = (
                    train_metrics["score_loss"]
                )

            if "kl_loss" in train_metrics:

                log["train/kl_loss"] = (
                    train_metrics["kl_loss"]
                )

            # Componentes de validación

            if "pred_loss" in val_metrics:

                log["val/pred_loss"] = (
                    val_metrics["pred_loss"]
                )

            if "score_loss" in val_metrics:

                log["val/score_loss"] = (
                    val_metrics["score_loss"]
                )

            if "kl_loss" in val_metrics:

                log["val/kl_loss"] = (
                    val_metrics["kl_loss"]
                )


        elif args.task == "vanilla":

            K_vanilla = (
                args.val_num_samples
                if args.predictor == "PredictorVAE"
                else args.num_modes
            )

            log = {
                "epoch": epoch + 1,

                "train/loss": train_loss,
                "val/loss": val_loss,

                "train/ego_ADE": train_metrics["ADE"],
                "train/ego_FDE": train_metrics["FDE"],

                f"val/minADE@{K_vanilla}": val_metrics["minADE"],
                f"val/minFDE@{K_vanilla}": val_metrics["minFDE"],
                "val/ego_ADE": val_metrics["ADE"],
                "val/ego_FDE": val_metrics["FDE"],

                "lr": optimizer.param_groups[0]["lr"],
            }

            if args.use_planning:
                log.update(
                    get_current_cost_weights(
                        predictor
                    )
                )


        else:
            # =========================
            # JOINT
            # =========================

            log = {
                "epoch": epoch + 1,

                "train/loss": train_loss,
                "val/loss": val_loss,

                "train/ego_ADE": train_metrics[0],
                "train/ego_FDE": train_metrics[1],
                "train/neighbor_ADE": train_metrics[2],
                "train/neighbor_FDE": train_metrics[3],

                "val/ego_ADE": val_metrics["ego_ADE"],
                "val/ego_FDE": val_metrics["ego_FDE"],
                "val/neighbor_ADE": val_metrics["neighbor_ADE"],
                "val/neighbor_FDE": val_metrics["neighbor_FDE"],

                f"val/minADE@{K}": val_metrics["minADE"],
                f"val/minFDE@{K}": val_metrics["minFDE"],
                f"val/JADE@{K}": val_metrics["JADE"],
                f"val/JFDE@{K}": val_metrics["JFDE"],
                "val/CR@minJADE": val_metrics["CR_JADE"],

                "lr": optimizer.param_groups[0]["lr"],
            }

            if args.use_planning:
                log.update(
                    get_current_cost_weights(
                        predictor
                    )
                )


        wandb.log(
            log,
            step=epoch + 1
        )

        csv_path = os.path.join(script_dir, f"training_log/{args.name}/train_log.csv")
        if epoch == 0:
            with open(csv_path, "w") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(log.keys())
                writer.writerow(log.values())
        else:
            with open(csv_path, "a") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(log.values())


        if args.task == "prediction":

            model_name = (
                f"model_{epoch+1}_"
                f"ADE_{val_metrics['JADE']:.4f}.pth"
            )

        elif args.task == "vanilla":

            K_vanilla = (
                args.val_num_samples
                if args.predictor == "PredictorVAE"
                else args.num_modes
            )

            model_name = (
                f"model_{epoch+1}_"
                f"minADE{K_vanilla}_"
                f"{val_metrics['minADE']:.4f}.pth"
            )

        else:

            model_name = (
                f"model_{epoch+1}_"
                f"JADE_{val_metrics['JADE']:.4f}.pth"
            )

        torch.save(
            predictor.state_dict(),
            os.path.join(
                script_dir,
                f"training_log/{args.name}/",
                model_name,
            )
        )

        logging.info(f"Model saved in training_log/{args.name}\n")


    logging.info("=" * 60)
    logging.info("ENTRENAMIENTO COMPLETADO")
    logging.info("=" * 60)

@torch.no_grad()
def valid_epoch_vanilla(
    data_loader,
    predictor,
    planner,
    use_planning,
):
    predictor.eval()

    epoch_loss = []

    total_ADE = 0.0
    total_FDE = 0.0
    total_minADE = 0.0
    total_minFDE = 0.0
    total_samples = 0

    for batch in data_loader:

        ego = batch[0].to(args.device)
        neighbors = batch[1].to(args.device)
        ground_truth = batch[2].to(args.device)

        map_segments = None
        map_mask = None

        if len(batch) >= 5:
            map_segments = batch[3].to(args.device)
            map_mask = batch[4].to(args.device)

        gt_ego = ground_truth[:, 0, :, :2]
        B = ego.shape[0]

        current_state = torch.cat(
            [
                ego.unsqueeze(1),
                neighbors[..., :-1],
            ],
            dim=1,
        )[:, :, -1]

        # =====================================================
        # VAE
        # =====================================================

        if args.predictor == "PredictorVAE":

            if map_segments is None:
                outputs = predictor(
                    ego,
                    neighbors,
                    ground_truth,
                )
            else:
                outputs = predictor(
                    ego,
                    neighbors,
                    ground_truth,
                    map_segments,
                    map_mask,
                )

            (
                plans,
                cost_function_weights,
                mu,
                logvar,
                prior_mu,
                prior_logvar,
            ) = outputs

            plan_posterior = kinematic_model(
                plans[:, 0],
                ego[:, -1],
            )[:, :, :2]

            posterior_loss = F.smooth_l1_loss(
                plan_posterior,
                gt_ego,
                reduction="mean",
            )

            epoch_loss.append(
                posterior_loss.item()
            )

            # ---------------------------------------------
            # K muestras reales desde prior
            # ---------------------------------------------

            if map_segments is None:
                plans_all, cost_weights_inf, z = predictor.inference_vanilla(
                    ego,
                    neighbors,
                    num_samples=args.val_num_samples,
                    prior=(
                        "learned"
                        if args.use_prior
                        else "fixed"
                    ),
                )
            else:
                plans_all, cost_weights_inf, z = predictor.inference_vanilla(
                    ego,
                    neighbors,
                    map_segments=map_segments,
                    map_mask=map_mask,
                    num_samples=args.val_num_samples,
                    prior=(
                        "learned"
                        if args.use_prior
                        else "fixed"
                    ),
                )

            K = plans_all.shape[1]
            trajs = torch.stack(
                [
                    kinematic_model(plans_all[:, k], ego[:, -1])[:, :, :2]
                    for k in range(K)
                ],
                dim=1,
            )
            gt_expanded = gt_ego[:, None].expand(-1, K, -1, -1)
            dist = torch.norm(trajs - gt_expanded, dim=-1)
            ade_k = dist.mean(dim=-1)
            fde_k = dist[..., -1]
            total_minADE += ade_k.min(dim=1).values.sum().item()
            total_minFDE += fde_k.min(dim=1).values.sum().item()

            # Use the mean VAE prediction for the validation planning input.
            plan_controls = plans_all.mean(dim=1)
            if cost_weights_inf.dim() == 3:
                w = cost_weights_inf.mean(dim=1)
            else:
                w = cost_weights_inf
            w = torch.clamp(
                torch.nan_to_num(w, nan=1.0, posinf=20.0, neginf=1e-2),
                min=1e-2,
                max=20.0,
            )

            if use_planning:
                planner_inputs = {
                    "control_variables": plan_controls.reshape(B, -1),
                    "current_state": current_state,
                    "gt_trajectory": gt_ego,
                    "w_acc": w[:, 0].unsqueeze(1),
                    "w_jerk": w[:, 1].unsqueeze(1),
                    "w_omega": w[:, 2].unsqueeze(1),
                    "w_omega_change": w[:, 3].unsqueeze(1),
                    "w_speed_limit": w[:, 5].unsqueeze(1),
                    "w_endpoint_goal": w[:, 6].unsqueeze(1),
                }
                if getattr(planner, "use_map", False):
                    planner_inputs["map_segments"] = map_segments
                    planner_inputs["map_mask"] = map_mask.float()
                    planner_inputs["w_obstacle"] = w[:, 7].unsqueeze(1)
                final_values, _ = planner.layer.forward(planner_inputs)
                selected_controls = final_values["control_variables"].reshape(B, 12, 2)
                selected_traj = kinematic_model(
                    selected_controls, ego[:, -1], dt=0.4
                )[:, :, :2]
            else:
                selected_controls = plan_controls
                selected_traj = trajs[:, 0]

            selected_dist = torch.norm(selected_traj - gt_ego, dim=-1)
            total_ADE += selected_dist.mean(dim=-1).sum().item()
            total_FDE += selected_dist[:, -1].sum().item()

        # =====================================================
        # Predictor normal
        # =====================================================

        else:

            if map_segments is None:
                plans, scores,cost_function_weights = predictor(
                    ego,
                    neighbors,
                )
            else:
                plans, scores, cost_function_weights = predictor(
                    ego,
                    neighbors,
                    map_segments,
                    map_mask,
                )

            M = plans.shape[1]

            trajs = torch.stack(
                [
                    kinematic_model(
                        plans[:, m],
                        ego[:, -1],
                    )[:, :, :2]
                    for m in range(M)
                ],
                dim=1,
            )

            gt_expanded = gt_ego[:, None].expand(
                -1,
                M,
                -1,
                -1,
            )

            dist = torch.norm(
                trajs - gt_expanded,
                dim=-1,
            )

            ade_modes = dist.mean(dim=-1)
            fde_modes = dist[..., -1]

            selected_mode = scores.argmax(dim=1)

            batch_ids = torch.arange(
                B,
                device=ego.device,
            )

            if use_planning:

                # =================================================
                # Modo que realmente elegiría la red en inferencia
                # =================================================

                plan_controls = plans[
                    batch_ids,
                    selected_mode,
                ]

                # Necesitamos los cost weights.
                # Cambia arriba:
                #
                # plans, scores, _ = predictor(...)
                #
                # por:
                #
                # plans, scores, cost_function_weights = predictor(...)

                w = torch.nan_to_num(
                    cost_function_weights,
                    nan=1.0,
                    posinf=20.0,
                    neginf=1e-2,
                )

                w = torch.clamp(
                    w,
                    min=1e-2,
                    max=20.0,
                )

                planner_inputs = {
                    "control_variables":
                        plan_controls.reshape(
                            B,
                            -1,
                        ),

                    "current_state":
                        current_state,

                    "gt_trajectory":
                        gt_ego,

                    "w_acc":
                        w[:, 0].unsqueeze(1),

                    "w_jerk":
                        w[:, 1].unsqueeze(1),

                    "w_omega":
                        w[:, 2].unsqueeze(1),

                    "w_omega_change":
                        w[:, 3].unsqueeze(1),

                    # w[:,4] collision NO se usa

                    "w_speed_limit":
                        w[:, 5].unsqueeze(1),

                    "w_endpoint_goal":
                        w[:, 6].unsqueeze(1),
                }

                if getattr(planner, "use_map", False):

                    planner_inputs["map_segments"] = (
                        map_segments.to(
                            device=plan_controls.device,
                            dtype=plan_controls.dtype,
                        )
                    )

                    planner_inputs["map_mask"] = (
                        map_mask.to(
                            device=plan_controls.device,
                            dtype=plan_controls.dtype,
                        )
                    )

                    planner_inputs["w_obstacle"] = (
                        w[:, 7].unsqueeze(1)
                    )

                final_values, _ = planner.layer.forward(
                    planner_inputs
                )

                u_opt = final_values[
                    "control_variables"
                ].reshape(
                    B,
                    -1,
                    2,
                )

                selected_traj = kinematic_model(
                    u_opt,
                    ego[:, -1],
                    dt=0.4,
                )[:, :, :2]

                selected_dist = torch.norm(
                    selected_traj - gt_ego,
                    dim=-1,
                )

                selected_ADE = selected_dist.mean(
                    dim=-1
                )

                selected_FDE = selected_dist[:, -1]

            else:

                selected_ADE = ade_modes[
                    batch_ids,
                    selected_mode,
                ]

                selected_FDE = fde_modes[
                    batch_ids,
                    selected_mode,
                ]

            minADE = ade_modes.min(dim=1).values
            minFDE = fde_modes.min(dim=1).values

            total_ADE += selected_ADE.sum().item()
            total_FDE += selected_FDE.sum().item()

            total_minADE += minADE.sum().item()
            total_minFDE += minFDE.sum().item()

            best_mode = ade_modes.argmin(dim=1)

            score_loss = F.cross_entropy(
                scores,
                best_mode,
            )

            best_plan = trajs[
                batch_ids,
                best_mode,
            ]

            imitation_loss = F.smooth_l1_loss(
                best_plan,
                gt_ego,
                reduction="mean",
            )

            loss = (
                args.lambda_imitation * imitation_loss
                + args.lambda_score * score_loss
            )

            epoch_loss.append(loss.item())

        total_samples += B

    denom = max(total_samples, 1)

    metrics = {
        "minADE": total_minADE / denom,
        "minFDE": total_minFDE / denom,
    }

    metrics["ADE"] = total_ADE / denom
    metrics["FDE"] = total_FDE / denom

    logging.info(
        f"\nVanilla validation:"
        f"\n  minADE: {metrics['minADE']:.4f}"
        f"\n  minFDE: {metrics['minFDE']:.4f}"
    )

    if args.predictor != "PredictorVAE":
        logging.info(
            f"  Selected ADE: {metrics['ADE']:.4f}"
            f"\n  Selected FDE: {metrics['FDE']:.4f}"
        )

    return np.mean(epoch_loss), metrics
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training")

    # Experiment and data
    parser.add_argument("--name", type=str, help='log name (default: "Exp1")', default="Exp1")
    parser.add_argument("--train_set", type=str, help="path to train datasets", required=True)
    parser.add_argument("--valid_set", type=str, help="path to validation datasets", required=True)
    parser.add_argument("--dataset", type=str, default="eth_ucy", choices=["eth_ucy", "thor_magni"], help="Dataset usado para mapear scene_id a nombres de carpetas de mapa.")
    parser.add_argument("--task", type=str, default="joint", choices=["joint", "prediction", "vanilla"], help=("joint: prediccion de peatones + ego + planner; prediction: prediccion pura multiagente; vanilla: solo prediccion/planificacion del ego."))
    parser.add_argument("--predictor", type=str, help="Predictor PredictorVAE", default="Predictor")
    parser.add_argument("--kinematic_model", type=str, default="ddr", choices=["ddr", "bicycle"], help="Modelo cinemático del ego: ddr o bicycle")
    parser.add_argument("--predict_positions", action="store_true", help="predecir posiciones (x,y) absolutas en vez de desplazamientos (dx,dy) para vecinos")
    parser.add_argument("--num_modes", type=int, default=20, help="Número de modos multimodales para Predictor. En PredictorVAE se ignora durante train.")
    parser.add_argument("--use_prior", action="store_true", help="Aprender distribución prior (default: False)", default=False)
    parser.add_argument("--vae_pooling", choices=["gmp", "gap"], default="gmp", help="Pooling de agentes para PredictorVAE: max (gmp, default) o promedio (gap).")

    # Training schedule and optimizer
    parser.add_argument("--seed", type=int, help="fix random seed", default=42)
    parser.add_argument("--num_workers", type=int, default=8, help="number of workers used for dataloader")
    parser.add_argument("--pretrain_epochs", type=int, help="epochs of pretraining predictor", default=2)
    parser.add_argument("--train_epochs", type=int, help="epochs of training", default=10)
    parser.add_argument("--batch_size", type=int, help="batch size (default: 32)", default=32)
    parser.add_argument("--learning_rate", type=float, help="learning rate (default: 2e-4)", default=2e-4)
    parser.add_argument( "--weight_decay", type=float, default=1e-4, help="L2 weight decay del optimizador." )
    parser.add_argument( "--grad_clip", type=float, default=1.0, help="Norma máxima para gradient clipping." )
    parser.add_argument( "--scheduler_step", type=int, default=3 )

    parser.add_argument( "--scheduler_gamma", type=float, default=0.99 )
    parser.add_argument("--device", type=str, help="run on which device (default: cuda)", default="cuda")
    parser.add_argument( "--finetune_from", type=str, default=None, help="Checkpoint .pth desde el cual iniciar fine-tuning." )

    parser.add_argument( "--contextual_cost_weights", action="store_true", help="Generar los pesos de costo a partir del contexto de cada muestra." )

    # Losses and validation
    parser.add_argument("--lambda_pred",       type=float, default=1,  help="peso perdida de prediccion")
    parser.add_argument("--lambda_score",      type=float, default=0.2,  help="peso perdida de score")
    parser.add_argument("--lambda_imitation",  type=float, default=1,  help="peso perdida de imitacion")
    parser.add_argument("--lambda_cost",       type=float, default=1e-3, help="peso del costo Theseus (solo con planning)")
    parser.add_argument( "--beta_kl", type=float, default=1.0, help="Peso beta de la pérdida KL del VAE." )
    parser.add_argument( "--val_num_samples", type=int, default=20, help="Número de muestras usadas para métricas multimodales de validación." )

    parser.add_argument( "--ped_collision_threshold", type=float, default=0.4, help="Umbral peatón-peatón para CR@minJADE." )

    # Planning and kinematics
    parser.add_argument("--use_planning", action="store_true", help="if use integrated planning module (default: False)", default=False)
    parser.add_argument("--max_speed", type=float, default=1.5, help="velocidad maxima permitida para el ego en m/s")

    # Map
    parser.add_argument("--use_map", action="store_true", help="Activar contexto de mapa (segmentos locales).")
    parser.add_argument("--map_root", type=str, default="mapa", help="Raíz del mapa: mapa/<scene>/obstacles.txt")
    parser.add_argument("--map_radius", type=float, default=7.0, help="Radio del mapa local alrededor del ego.")
    parser.add_argument("--map_max_segments", type=int, default=25, help="Máximo # de segmentos locales (padding).")
    parser.add_argument("--map_prefilter_margin", type=float, default=1.0, help="Margen extra para el prefiltrado (metros).")
    parser.add_argument( "--obstacle_margin", type=float, default=0.35, help="Distancia mínima deseada contra obstáculos del mapa en el planner." )
    parser.add_argument( "--all_scenes", action="store_true", help=( "Entrena por separado los cinco splits ETH/UCY leave-one-out " "y THOR-MAGNI datathor/step1_radius7." ), )
    args = parser.parse_args()

    if args.task == "prediction":
        if args.use_planning:
            raise ValueError(
                "--task prediction no puede usarse con --use_planning"
            )

        if args.use_map:
            raise ValueError(
                "--task prediction no utiliza --use_map"
            )

    if args.kinematic_model == "ddr":
        kinematic_model = ddr_model
    elif args.kinematic_model == "bicycle":
        kinematic_model = bicycle_model
    else:
        raise ValueError(f"Modelo cinemático no soportado: {args.kinematic_model}")
    
    if args.device.startswith("cuda") and torch.cuda.is_available():
        # fuerza el device global a 0 para que Theseus no intente cuda:1
        torch.cuda.set_device(0)
        # normaliza "cuda" -> "cuda:0"
        if args.device == "cuda":
            args.device = "cuda:0"
    
    if args.predictor == "PredictorVAE":
        NUM_MODES = 1
    else:
        NUM_MODES = args.num_modes

    """WANDB"""

    if args.all_scenes:
        if args.finetune_from:
            raise ValueError(
                "--finetune_from no se puede compartir automáticamente entre "
                "splits; ejecuta cada split por separado."
            )
        step_root = os.path.abspath(
            os.path.join(os.path.dirname(args.train_set), "..", "..")
        )
        eth_splits = [
            (scene, os.path.join(step_root, scene), "eth_ucy")
            for scene in [
                "eth-hotel", "eth-univ", "ucy-zara01", "ucy-zara02", "ucy-univ"
            ]
        ]
        thor_splits = []
        if args.task != "prediction":
            thor_root = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "data", "datathor", "step1_radius7",
            )
            thor_splits.append(
                ("thor_magni_step1_radius7", thor_root, "thor_magni")
            )
        splits = eth_splits + thor_splits
        if not splits:
            raise ValueError("No hay escenas disponibles para esta tarea y dataset.")
        base_name = args.name
        all_runs_name = f"{base_name}_all_scenes"
        all_runs_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "training_log",
            all_runs_name,
        )
        os.makedirs(all_runs_dir, exist_ok=True)
        manifest_path = os.path.join(
            all_runs_dir, "all_scenes_manifest.json"
        )
        manifest = {
            "training_root": all_runs_dir,
            "checkpoints": {},
        }

        for split_name, split_root, dataset_name in splits:
            train_path = os.path.join(split_root, "train", "data.npz")
            valid_path = os.path.join(split_root, "val", "data.npz")
            if not os.path.isfile(train_path) or not os.path.isfile(valid_path):
                raise FileNotFoundError(
                    f"Faltan datos de train/val para {split_name}: {split_root}"
                )
            args.train_set = train_path
            args.valid_set = valid_path
            args.dataset = dataset_name
            args.name = f"{all_runs_name}/{split_name}"
            run = wandb.init(
                project="DIPP(primera prueba)",
                name=f"{base_name}_{split_name}",
                config=vars(args),
            )
            args.name = f"{args.name}_{run.id}"
            print(f"[WANDB] Run ID: {run.id}")
            print(f"[WANDB] Training folder: {args.name}")
            try:
                model_training()
            finally:
                wandb.finish()
            split_log_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "training_log",
                args.name,
            )
            checkpoints = []
            for filename in os.listdir(split_log_dir):
                if not filename.startswith("model_") or not filename.endswith(".pth"):
                    continue
                try:
                    epoch = int(filename.split("_", 2)[1])
                except (IndexError, ValueError):
                    continue
                checkpoints.append((epoch, filename))
            if not checkpoints:
                raise FileNotFoundError(
                    f"No se generó ningún checkpoint para {split_name}: "
                    f"{split_log_dir}"
                )
            _, checkpoint_name = max(checkpoints)
            manifest["checkpoints"][split_name] = os.path.relpath(
                os.path.join(split_log_dir, checkpoint_name),
                all_runs_dir,
            )
            with open(manifest_path, "w", encoding="utf-8") as manifest_file:
                json.dump(manifest, manifest_file, indent=2, ensure_ascii=False)
    else:
        run = wandb.init(
            project="DIPP(primera prueba)",
            name=args.name,
            config=vars(args)
        )

        # IMPORTANTE: hacerlo ANTES de model_training()
        args.name = f"{args.name}_{run.id}"

        print(f"[WANDB] Run ID: {run.id}")
        print(f"[WANDB] Training folder: {args.name}")

        model_training()

        wandb.finish()

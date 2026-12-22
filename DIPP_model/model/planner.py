import torch
import theseus as th
from utils.train_utils import bicycle_model , ddr_model

# ================================
# u: (B, 2T) -> control: (B, T, 2)
# ================================
def _reshape_control(u: torch.Tensor):
    T = u.shape[-1] // 2
    return u.view(-1, T, 2), T

# =========================
""" Residual functions"""
# =========================

def speed_limit_residual(optim_vars, aux_vars):
    u = optim_vars[0].tensor
    control, T = _reshape_control(u)

    current_state = aux_vars[0].tensor
    dt = aux_vars[1].tensor[0]
    max_speed = aux_vars[2].tensor[0]

    ego_current_state = current_state[:, 0]

    ego_traj = model(control, ego_current_state, dt=dt)

    # model devuelve [x, y, theta, v]
    speed = ego_traj[:, :, 3]

    speed_violation = torch.clamp(speed - max_speed, min=0.0)

    return speed_violation

def acceleration_residual(optim_vars, aux_vars):
    u = optim_vars[0].tensor                 # (B, 2T)
    control, T = _reshape_control(u)         # (B, T, 2)
    acc = control[:, :, 0]                   # (B, T)
    return acc

def jerk_residual(optim_vars, aux_vars):
    u = optim_vars[0].tensor
    control, T = _reshape_control(u)
    acc = control[:, :, 0]                   # (B, T)
    dt = aux_vars[0].tensor[0]               # scalar tensor (no .item())
    return torch.diff(acc, dim=1) / dt       # (B, T-1)

def omega_residual(optim_vars, aux_vars):
    u = optim_vars[0].tensor
    control, T = _reshape_control(u)
    omega = control[:, :, 1]      # (B, T)
    return omega

def omega_change_residual(optim_vars, aux_vars):
    u = optim_vars[0].tensor
    control, T = _reshape_control(u)
    omega = control[:, :, 1]
    dt = aux_vars[0].tensor[0]
    return torch.diff(omega, dim=1) / dt

def collision_avoidance_residual(optim_vars, aux_vars):
    """
    Soporta:

    Single future:
        predictions: (B, N, T, 2)

    Multi-future VAE:
        predictions: (B, K, N, T, 2)

    Returns:
        (B, T)

    En multi-future devuelve el RMS de los residuos de colisión
    sobre las K hipótesis, de modo que el costo cuadrático de
    Theseus equivale al promedio de costos sobre K.
    """

    u = optim_vars[0].tensor
    control, T = _reshape_control(u)

    predictions = aux_vars[0].tensor
    current_state = aux_vars[1].tensor
    dt = aux_vars[2].tensor[0]
    safety_distance = aux_vars[3].tensor[0]

    ego_current_state = current_state[:, 0]

    ego_traj = model(
        control,
        ego_current_state,
        dt=dt
    )

    ego_pos = ego_traj[:, :, :2]  # (B,T,2)

    # =========================================================
    # CASO NORMAL
    # predictions: (B,N,T,2)
    # =========================================================
    if predictions.dim() == 4:

        neighbors_pos = predictions[..., :2]

        # vecinos válidos
        neighbor_valid_mask = (
            neighbors_pos.abs()
            .sum(dim=(-1, -2)) > 0.01
        )  # (B,N)

        distances = torch.norm(
            ego_pos.unsqueeze(1) - neighbors_pos,
            dim=-1
        )  # (B,N,T)

        distances = torch.where(
            neighbor_valid_mask.unsqueeze(-1),
            distances,
            torch.full_like(distances, 1e4)
        )

        # vecino más cercano
        min_distances = distances.min(dim=1).values
        # (B,T)

        collision = torch.clamp(
            safety_distance - min_distances,
            min=0.0
        )

        return 0.1 * collision

    # =========================================================
    # MULTI-FUTURE VAE
    # predictions: (B,K,N,T,2)
    # =========================================================
    elif predictions.dim() == 5:

        neighbors_pos = predictions[..., :2]

        # (B,K,N)
        neighbor_valid_mask = (
            neighbors_pos.abs()
            .sum(dim=(-1, -2)) > 0.01
        )

        # ego:
        # (B,T,2)
        # ->
        # (B,1,1,T,2)
        ego_pos_exp = ego_pos[:, None, None, :, :]

        distances = torch.norm(
            ego_pos_exp - neighbors_pos,
            dim=-1
        )  # (B,K,N,T)

        distances = torch.where(
            neighbor_valid_mask.unsqueeze(-1),
            distances,
            torch.full_like(distances, 1e4)
        )

        # =====================================================
        # Peatón más cercano DENTRO de cada futuro
        # =====================================================
        min_distances = distances.min(dim=2).values
        # (B,K,T)

        collision = torch.clamp(
            safety_distance - min_distances,
            min=0.0
        )  # (B,K,T)

        # =====================================================
        # RMS sobre las K muestras
        #
        # Theseus minimizará residual^2:
        #
        # residual^2 =
        #     mean_k(collision_k^2)
        #
        # Esto representa el costo esperado sobre K.
        # =====================================================
        collision_rms = torch.sqrt(
            torch.mean(
                collision.pow(2),
                dim=1
            ).clamp_min(1e-12)
        )  # (B,T)

        return 0.1 * collision_rms

    else:

        raise ValueError(
            "predictions debe tener shape "
            "(B,N,T,2) o (B,K,N,T,2), "
            f"pero llegó {tuple(predictions.shape)}"
        )

def obstacle_avoidance_residual(optim_vars, aux_vars):
    """
    Penaliza cercanía del ego a obstáculos del mapa.

    aux_vars:
      0: map_segments     (B, M, 4) segmentos [x1,y1,x2,y2] en ego-frame
      1: map_mask         (B, M) bool
      2: current_state    (B, 1+K, state_dim)
      3: dt               scalar
      4: obstacle_margin  scalar

    returns:
      (B, T)
    """
    u = optim_vars[0].tensor
    control, T = _reshape_control(u)

    map_segments = aux_vars[0].tensor           # (B, M, 4)
    map_mask = aux_vars[1].tensor > 0.5       # (B, M)
    current_state = aux_vars[2].tensor
    dt = aux_vars[3].tensor[0]
    obstacle_margin = aux_vars[4].tensor[0]

    ego_current_state = current_state[:, 0]
    ego_traj = model(control, ego_current_state, dt=dt)
    ego_pos = ego_traj[:, :, :2]                # (B, T, 2)

    A = map_segments[:, :, 0:2]                 # (B, M, 2)
    Bp = map_segments[:, :, 2:4]                # (B, M, 2)

    # Expandir:
    # P:  (B, T, 1, 2)
    # A:  (B, 1, M, 2)
    # Bp: (B, 1, M, 2)
    P = ego_pos.unsqueeze(2)
    A = A.unsqueeze(1)
    Bp = Bp.unsqueeze(1)

    AB = Bp - A
    AP = P - A

    ab2 = (AB * AB).sum(dim=-1).clamp_min(1e-8)   # (B,1,M)
    t = (AP * AB).sum(dim=-1) / ab2               # (B,T,M)
    t = torch.clamp(t, 0.0, 1.0)

    closest = A + t.unsqueeze(-1) * AB            # (B,T,M,2)
    diff = P - closest
    dist = torch.sqrt((diff * diff).sum(dim=-1).clamp_min(1e-6))

    # Ignorar segmentos padding
    dist = torch.where(
        map_mask.unsqueeze(1).expand_as(dist),
        dist,
        torch.ones_like(dist) * 1e4
    )

    min_dist, _ = torch.min(dist, dim=2)           # (B,T)

    obstacle_violation = torch.clamp(
        obstacle_margin - min_dist,
        min=0.0
    )

    return 0.1 * obstacle_violation

def endpoint_goal_residual(optim_vars, aux_vars):
    """
    Costo de acercamiento al último punto del GT del ego.

    aux_vars:
      0: gt_trajectory (B, T, D)   contiene al menos [x, y]
      1: current_state (B, 1+K, 6/8)
      2: dt

    returns:
      (B, 2)  error final en x,y
    """

    u = optim_vars[0].tensor
    control, T = _reshape_control(u)

    gt_trajectory = aux_vars[0].tensor       # (B, T, D)
    current_state = aux_vars[1].tensor       # (B, 1+K, state_dim)
    dt = aux_vars[2].tensor[0]

    ego_current_state = current_state[:, 0]  # (B, state_dim)

    # Simulamos trayectoria del ego con los controles optimizados
    ego_traj = model(control, ego_current_state, dt=dt)  # (B, T, 4)

    # Última posición planeada
    pred_final_pos = ego_traj[:, -1, :2]      # (B, 2)

    # Última posición del ground truth del ego
    gt_final_pos = gt_trajectory[:, -1, :2]   # (B, 2)

    # Residuo: diferencia final en x,y
    endpoint_error = pred_final_pos - gt_final_pos  # (B, 2)

    return 0.1 * endpoint_error


# =========================
# Objective builder
# =========================
def build_objective(
    objective: th.Objective, # Contenedor para agregar residuales, el optimizador minimiza la suma de estos.
    control_variables: th.Vector, # Variable de optimizacion (control), lo que Theseus ajusta
    current_state: th.Variable, # th.variable son variables auxiliares no optimizables
    predictions: th.Variable,
    gt_trajectory: th.Variable,
    weights: dict,
    trajectory_len: int,
    dt_var: th.Variable,
    safety_distance_var: th.Variable,
    max_speed_var: th.Variable,
    vectorize: bool = True,
    use_map: bool = False,
    use_pedestrian_cost: bool = True,
    map_segments=None,
    map_mask=None,
    obstacle_margin_var=None,
    ):
    T = trajectory_len
    Tm1 = max(T - 1, 1)

    # Comfort
    objective.add(th.AutoDiffCostFunction([control_variables], acceleration_residual, T, weights["acc"], autograd_vectorize=vectorize, name="acceleration"))
    objective.add(th.AutoDiffCostFunction([control_variables], jerk_residual, Tm1, weights["jerk"], aux_vars=[dt_var], autograd_vectorize=vectorize, name="jerk"))
    objective.add(th.AutoDiffCostFunction([control_variables], omega_residual, T, weights["omega"], autograd_vectorize=vectorize, name="omega"))
    objective.add(th.AutoDiffCostFunction([control_variables], omega_change_residual, Tm1, weights["omega_change"], aux_vars=[dt_var], autograd_vectorize=vectorize, name="omega_change"))
    objective.add(th.AutoDiffCostFunction([control_variables], speed_limit_residual, T, weights["speed_limit"], aux_vars=[current_state, dt_var, max_speed_var], autograd_vectorize=vectorize,
        name="speed_limit"))
    
    if use_pedestrian_cost:
         objective.add(th.AutoDiffCostFunction([control_variables], collision_avoidance_residual, T, weights["collision"], aux_vars=[predictions, current_state, dt_var, safety_distance_var],
            autograd_vectorize=vectorize, name="collision_avoidance"))
    if use_map:
        objective.add(
            th.AutoDiffCostFunction(
                [control_variables],
                obstacle_avoidance_residual,
                T,
                weights["obstacle"],
                aux_vars=[
                    map_segments,
                    map_mask,
                    current_state,
                    dt_var,
                    obstacle_margin_var,
                ],
                autograd_vectorize=vectorize,
                name="obstacle_avoidance"
            )
        )
    objective.add(th.AutoDiffCostFunction([control_variables], endpoint_goal_residual, 2, weights["endpoint_goal"], aux_vars=[gt_trajectory, current_state, dt_var],
            autograd_vectorize=vectorize, name="endpoint_goal"))

    return objective


# =========================
# MotionPlanner class
# =========================
class MotionPlanner:
    """
    Cost weights learnables:
    - acc
    - jerk
    - omega
    - omega_change
    - collision
    - speed_limit
    - endpoint_goal
    - obstacle (si use_map=True)
    """
    def __init__(
        self,
        trajectory_len: int,
        device,
        test: bool = False,
        dt: float = 0.4,
        safety_distance: float = 0.5,
        max_speed: float = 1.5,
        use_map: bool = False,
        use_pedestrian_cost: bool = True,
        map_max_segments: int = 10,
        obstacle_margin: float = 0.35,
        kinematic_model: str = "ddr",
        planner_all_samples: bool = False,
        num_prediction_samples: int = 1,
    ):
        self.planner_all_samples = planner_all_samples
        self.num_prediction_samples = num_prediction_samples
        self.use_pedestrian_cost = bool(
            use_pedestrian_cost
        )

        global model

        if kinematic_model == "ddr":
            model = ddr_model
        elif kinematic_model == "bicycle":
            model = bicycle_model
        else:
            raise ValueError(
                f"Unknown kinematic model: {kinematic_model}"
            )
        
        self.device = torch.device(device)

        if self.device.type == "cuda":
            torch.cuda.set_device(self.device.index or 0)
        self.T = trajectory_len
        self.use_map = bool(use_map)
        self.map_max_segments = int(map_max_segments)
        self.obstacle_margin = float(obstacle_margin)

        # Variables
        self.control_variables = th.Vector(dof=trajectory_len * 2, name="control_variables")

        if self.use_pedestrian_cost:
            if self.planner_all_samples:

                # Multi-future VAE:
                # (B, K, N, T, 2)
                self.predictions = th.Variable(
                    torch.empty(
                        1,
                        self.num_prediction_samples,
                        10,
                        trajectory_len,
                        2,
                        device=self.device,
                    ),
                    name="predictions"
                )
                self.use_pedestrian_cost = bool(
                    use_pedestrian_cost
                )

            else:

                # Comportamiento original:
                # (B, N, T, 2)
                self.predictions = th.Variable(
                    torch.empty(
                        1,
                        10,
                        trajectory_len,
                        2,
                        device=self.device,
                    ),
                    name="predictions"
                )
        else:
            self.predictions = None
        self.current_state = th.Variable(torch.empty(1, 11, 6), name="current_state")
        self.gt_trajectory = th.Variable(torch.empty(1, trajectory_len, 2, device=self.device), name="gt_trajectory")

        if self.use_map:
            self.map_segments = th.Variable(
                torch.empty(1, self.map_max_segments, 4, device=self.device),
                name="map_segments"
            )

            self.map_mask = th.Variable(
                torch.empty(
                    1,
                    self.map_max_segments,
                    dtype=torch.float32,
                    device=self.device
                ),
                name="map_mask"
            )

            self.obstacle_margin_var = th.Variable(
                torch.tensor([obstacle_margin], dtype=torch.float32, device=self.device),
                name="obstacle_margin"
            )
        else:
            self.map_segments = None
            self.map_mask = None
            self.obstacle_margin_var = None

        self.dt_var = th.Variable(
            torch.tensor(
                [dt],
                dtype=torch.float32,
                device=self.device,
            ),
            name="dt"
        )

        if self.use_pedestrian_cost:
            self.safety_distance_var = th.Variable(
                torch.tensor(
                    [safety_distance],
                    dtype=torch.float32,
                    device=self.device,
                ),
                name="safety_distance"
            )
        else:
            self.safety_distance_var = None

        self.max_speed_var = th.Variable(
            torch.tensor(
                [max_speed],
                dtype=torch.float32,
                device=self.device,
            ),
            name="max_speed"
        )

        # Learnable weights (7)
        self.cost_weights_vars = {
            "acc":          th.Variable(torch.rand(1), name="w_acc"),
            "jerk":         th.Variable(torch.rand(1), name="w_jerk"),
            "omega":        th.Variable(torch.rand(1), name="w_omega"),
            "omega_change": th.Variable(torch.rand(1), name="w_omega_change"),
            "collision":    th.Variable(torch.rand(1), name="w_collision"),
            "speed_limit":  th.Variable(torch.rand(1), name="w_speed_limit"),
            "endpoint_goal": th.Variable(torch.rand(1), name="w_endpoint_goal"),
        }

        if self.use_pedestrian_cost:

            self.cost_weights_vars["collision"] = th.Variable(
                torch.rand(1),
                name="w_collision"
            )
        if self.use_map:
            self.cost_weights_vars["obstacle"] = th.Variable(torch.rand(1), name="w_obstacle")

        self.cost_weights = {k: th.ScaleCostWeight(v) for k, v in self.cost_weights_vars.items()}

        # Objective
        objective = th.Objective()

        self.objective = build_objective(
            objective=objective,
            control_variables=self.control_variables,
            current_state=self.current_state,
            predictions=self.predictions,
            gt_trajectory=self.gt_trajectory,
            weights=self.cost_weights,
            trajectory_len=trajectory_len,
            dt_var=self.dt_var,
            safety_distance_var=self.safety_distance_var,
            max_speed_var=self.max_speed_var,
            vectorize=False,
            use_pedestrian_cost=self.use_pedestrian_cost,
            use_map=self.use_map,
            map_segments=self.map_segments,
            map_mask=self.map_mask,
            obstacle_margin_var=self.obstacle_margin_var,
        )

        # Optimizer
        if test:
            self.optimizer = th.GaussNewton(objective, th.CholeskyDenseSolver, vectorize=False, max_iterations=3, step_size=0.3, abs_err_tolerance=1e-2)
        else:
            self.optimizer = th.GaussNewton(objective, th.CholeskyDenseSolver, vectorize=False, max_iterations=5, step_size=0.15, abs_err_tolerance=1e-3)

        self.layer = th.TheseusLayer(self.optimizer, vectorize=False)
        self.layer.to(self.device)  
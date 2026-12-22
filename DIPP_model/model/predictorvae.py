import torch
from torch import nn
import torch.nn.functional as F
from model.predictor import *

def GAP(x):
    return x.mean(dim=2)

def GMP(x):
    return x.max(dim=2).values

# MLP to predict the Gaussian parameters, 
# we need two instances, one for the posteriori distribution and one for the prior
class mlp_gaussian(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(mlp_gaussian, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# samples of the posteriori or prior distribution
class reparametrization(nn.Module):
    def __init__(self):
        super(reparametrization, self).__init__()

    def forward(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

class DecoderVAE(nn.Module):

    def __init__(self, future_steps, token_dims, predict_positions=False):
        super().__init__()

        self._future_steps = future_steps
        self._predict_positions = predict_positions

        self.decode = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(token_dims, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, future_steps * 2),
        )

    def transform(self, prediction, current_state, dt=0.4,):

        if self._predict_positions:
            return prediction

        state0 = (current_state[:, :, 0:2].unsqueeze(2))
        states = (state0 + torch.cumsum(prediction * dt, dim=2))

        return states

    def forward(self, x, current_state,):
        """
        x:  (B,A,token_dims)
        current_state:   (B,A,F)
        """

        B, A, _ = x.shape

        decoded = self.decode(x).view(B, A, self._future_steps, 2)

        return self.transform(decoded, current_state,)
    
class EgoDecoderVAE(nn.Module):
    def __init__(self, future_steps, token_dims, num_cost_weights=7, contextual_cost_weights=False):
        super(EgoDecoderVAE, self).__init__()
        self._future_steps = future_steps
        self.contextual_cost_weights = contextual_cost_weights

        # salida: controles [a, steering] por paso
        self.decode = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(token_dims, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, future_steps * 2)
        )
         # MLP que genera los pesos de la función de costo a partir de un dummy input fijo
        # Entrada dummy = tensor de unos de tamaño (1, 1) → se aprende qué pesos usar
        if self.contextual_cost_weights:
            self.cost_mlp = nn.Sequential(
                nn.Linear(token_dims, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, num_cost_weights)
            )
        else:
            self.cost_mlp = nn.Sequential(
                nn.Linear(1, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, num_cost_weights)
            )

            self.register_buffer(
                "dummy_input",
                torch.ones(1, 1, dtype=torch.float32)
            )

    def forward(self, x):
        """
        x: (B, token_dims)
        return:
            actions: (B, future_steps, 2)
        """
        B = x.shape[0]
        actions = self.decode(x).view(B, self._future_steps, 2)

         # cost_weights: generados por MLP desde dummy input fijo
        # El MLP aprende qué pesos son óptimos durante el entrenamiento
        if self.contextual_cost_weights:
            raw_weights = self.cost_mlp(x)    # (B, num_cost_weights)
        else:
            raw_weights = self.cost_mlp(self.dummy_input)
            raw_weights = raw_weights.expand(B, -1)

        cost_function_weights = F.softplus(raw_weights) + 1e-3

        return actions, cost_function_weights

class PredictorVAE(nn.Module):
    def __init__(self, future_steps, embed_dim=256, num_neighbors=10, 
                 num_modes=1, predict_positions=False, use_prior: bool = False, use_map : bool = False,
                   contextual_cost_weights=False, task="joint", pooling="gmp"):
        super(PredictorVAE, self).__init__()

        if task not in {"joint", "prediction", "vanilla"}:
            raise ValueError(f"task no soportado: {task}")
        
        self.task = task
        if pooling not in {"gap", "gmp"}:
            raise ValueError("pooling debe ser 'gap' o 'gmp'.")
        self.pooling = GAP if pooling == "gap" else GMP

        if (self.task == "prediction" and use_map):
            raise ValueError("task='prediction' no utiliza mapa.")
        
        self.use_map = use_map
        self._future_steps  = future_steps
        self._num_neighbors = num_neighbors 
        self.embed_dim      = embed_dim
        self.pedestrian_net = AgentEncoder(embed_dim=self.embed_dim)    # Encoding the history of each agent: ego and neighbors (embed_dim)
        self.agent_agent_net= Agent2AgentVAE(modes=num_modes, tokens_dim=embed_dim) # Inter agent attention module
        num_cost_weights = 8 if self.use_map else 7

        self.ego_decoder = None
        self.neighbor_decoder = None

        if self.task in ["joint", "vanilla"]:
            num_cost_weights = 8 if self.use_map else 7

            self.ego_decoder = EgoDecoderVAE(
                future_steps=self._future_steps,
                token_dims=288,
                num_cost_weights=num_cost_weights,
                contextual_cost_weights=contextual_cost_weights,
            )

        if self.task in ["joint", "prediction"]:
            self.neighbor_decoder = DecoderVAE(
                future_steps=self._future_steps,
                token_dims=288,
                predict_positions=predict_positions,
            )
        if self.use_map:
            self.map_encoder = MapEncoder(embed_dim=self.embed_dim)
            self.agent_map_net = Agent2Map(modes=num_modes, tokens_dim=self.embed_dim)
            self.map_fusion = nn.Linear(self.embed_dim * 2, self.embed_dim)
        self.priori_distribution = mlp_gaussian(input_dim=embed_dim, hidden_dim=256, output_dim=64)  # (B, 64) -> (B, 32) for mu and (B, 32) for logvar
        self.posterior_distribution = mlp_gaussian(input_dim=embed_dim*2, hidden_dim=256, output_dim=64)  # (B, 64) -> (B, 32) for mu and (B, 32) for logvar
        self.reparametrization_train = reparametrization()
        self.use_prior = use_prior

    def forward(self, *args, **kwargs,):

        if self.task == "joint":
            return self.forward_joint(*args, **kwargs,)

        elif self.task == "prediction":
            return self.forward_prediction(*args, **kwargs,)

        elif self.task == "vanilla":
            return self.forward_vanilla(*args, **kwargs,)

        raise RuntimeError(f"task inválido: {self.task}")

    """================================
                FORWARD JOINT
    ================================="""
    def forward_joint(self, ego, neighbors, ground_truth, map_segments=None, map_mask=None, 
                      return_attn: bool = False):
        """
        ego:       (B, T_obs, feat_dim)          
        neighbors: (B, num_neighbors, T_obs, feat_dim)
        ground_truth: (B, num_neighbors + 1, T_future, feat_dim)
        """
        B = ego.shape[0]
        N = self._num_neighbors

        ego_embed_history = self.pedestrian_net(ego)                 # (B,256)
        ego_embed_future  = self.pedestrian_net(ground_truth[:, 0])  # (B,256)

        # neighbors history: (B,N,T,F) -> (B*N,T,F) -> (B,N,256)
        Bh, Th, Fh = neighbors.shape[0], neighbors.shape[2], neighbors.shape[3]
        nei_hist = neighbors.reshape(B*N, Th, Fh)
        neighbor_embeds_history = self.pedestrian_net(nei_hist).reshape(B, N, -1)  # (B,N,256)

        # neighbors future from GT: ground_truth[:,1:] is (B,N,Tf,F)
        gt_nei = ground_truth[:, 1:1+N]    # (B,N,Tf,F)
        Bf, Tf, Ff = gt_nei.shape[0], gt_nei.shape[2], gt_nei.shape[3]
        nei_fut = gt_nei.reshape(B*N, Tf, Ff)
        neighbor_embeds_future = self.pedestrian_net(nei_fut).reshape(B, N, -1)    # (B,N,256)

        # Ego futuro GT
        ego_embed_future = self.pedestrian_net(
            ground_truth[:, 0]
        )
        # (B, 256)

        # Vecinos futuros GT
        gt_nei = ground_truth[:, 1:1 + N]
        # (B, N, T_future, F)

        Bf, Nf, Tf, Ff = gt_nei.shape

        nei_fut = gt_nei.reshape(B * N, Tf, Ff)

        neighbor_embeds_future = self.pedestrian_net(nei_fut).reshape(B, N, -1)
        # (B, N, 256)

        # Ego + vecinos futuros
        actors_future = torch.cat([ego_embed_future.unsqueeze(1), neighbor_embeds_future], dim=1)
        # (B, 1+N, 256)
        actors_history = torch.cat([ego_embed_history.unsqueeze(1), neighbor_embeds_history], dim=1)
        
        device = ego.device

        ego_mask = torch.zeros(B, 1, dtype=torch.bool, device=device)  # (B,1)
        neighbor_last = neighbors[:, :, -1, :]             # (B, N, feat_dim)
        neighbor_mask = (neighbor_last[:, :, 6] == 0)      # (B, N)  True = ausente (flag==0)
        actor_mask = torch.cat([ego_mask, neighbor_mask], dim=1)  # (B, 1+N)

        agent_agent = self.agent_agent_net(actors_history, actor_mask)

        attn_w = None

        if self.use_map and (map_segments is not None) and (map_mask is not None) and map_mask.any():
            # (B, M, 4) = [x1, y1, x2, y2]
            # map_segments: (B, M, 4) = [x1, y1, x2, y2]
            map_feats = map_segments.clone()
            map_valid = map_mask.bool().clone()

            # Caso peligroso:
            # alguna muestra del batch no tiene ningún segmento válido
            empty = ~map_valid.any(dim=1)  # (B,)

            if empty.any():
                # Creamos un segmento dummy [0,0,0,0]
                # para que MultiheadAttention no reciba "todo padding"
                map_valid[empty, 0] = True
                map_feats[empty, 0, :] = 0.0

            map_tokens = self.map_encoder(map_feats)  # (B, M, 256)

            # True = padding
            map_key_padding_mask = ~map_valid  # (B, M)

            agent_map = self.agent_map_net(
                actors_history,
                map_tokens,
                map_key_padding_mask
            )

            agent_agent = self.map_fusion(
                torch.cat([agent_agent, agent_map], dim=-1)
            )

        future_actor_mask = actor_mask  # (B, 1+N)
        agent_agent_future = self.agent_agent_net(actors_future, future_actor_mask)
        agent_agent_gap = self.pooling(agent_agent)
        agent_agent_future_gap = self.pooling(agent_agent_future)

        encoder_train = torch.cat([agent_agent_gap, agent_agent_future_gap], dim=-1)  # (B, 1, 512)

        """Priori distribution"""
        priori_mu = None
        priori_logvar = None

        if self.use_prior:
            priori = self.priori_distribution(agent_agent_gap)  # (B, 1, 64)
            priori_mu, priori_logvar = priori.chunk(2, dim=-1)  # (B, 1, 32), (B, 1, 32)

        # Posterior distribution
        posterior = self.posterior_distribution(encoder_train)  # (B, 1, 64)
        posterior_mu, posterior_logvar = posterior.chunk(2, dim=-1)

        # Sample z
        z = self.reparametrization_train(posterior_mu, posterior_logvar)

        # Concatenate z with encoder_history
        conditionated_encoded = torch.cat([agent_agent_gap, z], dim=-1)  # (B, 256 + 32)
        # print(f"conditionated_encoded.shape: {conditionated_encoded.shape}")
        conditionated_encoded = conditionated_encoded.squeeze(1)  # (B, 288)

        # ego controls
        plans, cost_function_weights = self.ego_decoder(conditionated_encoded)
        plans = plans.unsqueeze(1)   # (B, 1, T, 2)

        neighbor_tokens = agent_agent[:, :, 1:, :]   # (B,1,N,256)

        z_neighbors = z.unsqueeze(2).expand(-1, -1, self._num_neighbors, -1)  # (B,1,N,32)

        neighbor_conditioned = torch.cat([neighbor_tokens, z_neighbors], dim=-1)
        # (B,1,N,288)

        neighbor_conditioned = neighbor_conditioned[:, 0]
        # (B,N,288)

        current_state_neighbors = neighbors[:, :, -1, :6]
        # (B,N,6)

        predictions = self.neighbor_decoder(neighbor_conditioned, current_state_neighbors)
        # (B,N,T,2)

        predictions = predictions.unsqueeze(1)
        # (B,1,N,T,2)

        if return_attn:
            return plans, predictions, cost_function_weights, posterior_mu, posterior_logvar, priori_mu, priori_logvar, attn_w
        return plans, predictions, cost_function_weights, posterior_mu, posterior_logvar, priori_mu, priori_logvar

    """================================
                FORWARD PREDICTION
    ================================="""
    def forward_prediction(self, agents, ground_truth, agent_mask):
        """
        agents:         (B,A,Tobs,6)
        ground_truth:   (B,A,Tpred,F)
        agent_mask:     (B,A)
        """

        B, A, Tobs, Fdim = agents.shape

        Tf = ground_truth.shape[2]
        Ff = ground_truth.shape[3]

        padding_mask = ~agent_mask.bool()

        # Encode history
        hist_flat = agents.reshape(B * A, Tobs, Fdim)
        hist_embed = self.pedestrian_net(hist_flat).view(B, A, self.embed_dim)

        # Encode GT future
        future_flat = ground_truth.reshape(B * A, Tf, Ff)
        future_embed = self.pedestrian_net(future_flat).view(B, A, self.embed_dim)

        # Agent interactions
        history_context = self.agent_agent_net(hist_embed, padding_mask)
        future_context = self.agent_agent_net(future_embed, padding_mask)

        # Ambos: (B,1,A,256)
        history_context = history_context.masked_fill(padding_mask[:, None, :, None], 0.0)
        future_context = future_context.masked_fill(padding_mask[:, None, :, None], 0.0)

        # Masked pooling
        valid = agent_mask[:, None, :, None].float()
        valid_count = valid.sum(dim=2).clamp_min(1.0)
        history_gap = (history_context * valid).sum(dim=2) / valid_count
        future_gap = (future_context * valid).sum(dim=2) / valid_count        # (B,1,256)

        # Prior
        prior_mu = None
        prior_logvar = None

        if self.use_prior:
            prior = self.priori_distribution(history_gap)
            prior_mu, prior_logvar = (prior.chunk(2, dim=-1))

        # Posterior q(z | history, future)
        posterior_input = torch.cat([history_gap, future_gap], dim=-1)        # (B,1,512)
        posterior = self.posterior_distribution(posterior_input)

        mu, logvar = posterior.chunk(2, dim=-1)        # (B,1,32)

        z = self.reparametrization_train(mu, logvar)

        # Aumentar la influencia del latente en Prediction-only
        latent_scale = 3.0
        z_agents = (latent_scale * z).unsqueeze(2).expand(-1, -1, A, -1)
        conditioned = torch.cat([history_context, z_agents], dim=-1)        # (B,1,A,288)
        conditioned = conditioned[:, 0]        # (B,A,288)

        # Decode
        current_state = agents[:, :, -1, :6]
        predictions = self.neighbor_decoder(conditioned, current_state)        # (B,A,T,2)
        predictions = predictions.masked_fill(padding_mask[:, :, None, None], 0.0)
        predictions = predictions.unsqueeze(1)        # (B,1,A,T,2)

        return (predictions, mu, logvar, prior_mu, prior_logvar)
    
    """================================
                FORWARD VANILLA
    ================================="""
    def forward_vanilla(self, ego, neighbors, ground_truth, map_segments=None, map_mask=None,
                        return_attn: bool = False,):

        B = ego.shape[0]
        N = self._num_neighbors

        # Encode history
        ego_embed_history = self.pedestrian_net(ego)     # (B,256)
        Bh, Th, Fh = (neighbors.shape[0], neighbors.shape[2], neighbors.shape[3])
        nei_hist = neighbors.reshape(B * N, Th, Fh)
        neighbor_embeds_history = (self.pedestrian_net(nei_hist).reshape(B, N, -1))   # (B,N,256)
        actors_history = torch.cat([ego_embed_history.unsqueeze(1), neighbor_embeds_history], dim=1)  # (B,1+N,256)

        # Encode SOLO ego future GT for posterior
        ego_embed_future = self.pedestrian_net(ground_truth[:, 0])      # (B,256)
        ego_future_context = ego_embed_future.unsqueeze(1)              # (B,1,256)

        # Masks
        device = ego.device
        ego_mask = torch.zeros(B, 1, dtype=torch.bool, device=device)
        neighbor_last = neighbors[:, :, -1, :]
        neighbor_mask = (neighbor_last[:, :, 6] == 0)
        actor_mask = torch.cat([ego_mask, neighbor_mask], dim=1)

        # History context
        agent_agent = self.agent_agent_net(actors_history, actor_mask)      # (B,1,1+N,256)

        # Map context      
        attn_w = None

        if (self.use_map and map_segments is not None and map_mask is not None and map_mask.any()):
            map_feats = map_segments.clone()
            map_valid = map_mask.bool().clone()

            empty = ~map_valid.any(dim=1)

            if empty.any():
                map_valid[empty, 0] = True
                map_feats[empty, 0, :] = 0.0

            map_tokens = self.map_encoder(map_feats)
            map_key_padding_mask = ~map_valid

            if return_attn:
                agent_map, attn_w = self.agent_map_net(actors_history, map_tokens, map_key_padding_mask,
                                                       return_attn=True,)

            else:
                agent_map = self.agent_map_net(actors_history, map_tokens, map_key_padding_mask,)

            agent_agent = self.map_fusion(torch.cat([agent_agent, agent_map], dim=-1))


        # Context for posterior
        agent_agent_gap = self.pooling(agent_agent)        # (B,1,256)

        # En Vanilla el posterior NO usa futuros de vecinos.  # Solo utiliza el futuro GT del ego.
        agent_agent_future_gap = ego_future_context  # (B,1,256)

        # Prior
        priori_mu = None
        priori_logvar = None

        if self.use_prior:

            priori = self.priori_distribution(agent_agent_gap)
            priori_mu, priori_logvar = (priori.chunk(2, dim=-1))

        # Posterior
        encoder_train = torch.cat([agent_agent_gap, agent_agent_future_gap], dim=-1)      # (B,1,512)
        posterior = self.posterior_distribution(encoder_train)

        posterior_mu, posterior_logvar = (posterior.chunk(2, dim=-1))      # (B,1,32)

        z = self.reparametrization_train(posterior_mu, posterior_logvar)   # (B,1,32)

        # Condition ego context with z
        conditionated_encoded = torch.cat([agent_agent_gap, z], dim=-1)        # (B,1,288)
        conditionated_encoded = (conditionated_encoded.squeeze(1))             # (B,288)

        # Decode ONLY ego
        plans, cost_function_weights = (self.ego_decoder(conditionated_encoded))
        plans = plans.unsqueeze(1)        # (B,1,T,2)

        # NO neighbor_decoder
        if return_attn:
            return (plans, cost_function_weights, posterior_mu, posterior_logvar, priori_mu,
                    priori_logvar, attn_w)

        return (plans, cost_function_weights, posterior_mu, posterior_logvar, priori_mu, priori_logvar,)

    """=============================================================
                  INFERENCES
    ============================================================="""
    def inference(self, ego, neighbors, map_segments=None, map_mask=None, z=None, num_samples=1, prior="fixed", return_attn: bool = False):

        device = ego.device
        B = ego.shape[0]
        N = self._num_neighbors
        latent_dim = 32  

        ego_embed_history = self.pedestrian_net(ego)  # (B, 256)

        neighbor_embeds_history = torch.stack([self.pedestrian_net(neighbors[:, i]) for i in range(N)], dim=1)  # (B, N, 256)

        actors_history = torch.cat([ego_embed_history.unsqueeze(1), neighbor_embeds_history],  dim=1)  # (B, 1+N, 256)

        ego_mask = torch.zeros(B, 1, dtype=torch.bool, device=device)   # (B,1)
        neighbor_last = neighbors[:, :, -1, :]                          # (B,N,feat_dim)
        neighbor_mask = (neighbor_last[:, :, 6] == 0)                   # (B,N)
        actor_mask = torch.cat([ego_mask, neighbor_mask], dim=1)        # (B,1+N)

        # =====================================================
        #  Agent-agent interaction over history only
        # =====================================================
        agent_agent = self.agent_agent_net(actors_history, actor_mask)

        # -------------------------
        # Agent -> Map cross-attn
        # -------------------------
        attn_w = None

        if self.use_map and (map_segments is not None) and (map_mask is not None) and map_mask.any():

            # map_segments: (B, M, 4) = [x1, y1, x2, y2]
            map_feats = map_segments.clone()
            map_valid = map_mask.bool().clone()

            # Evitar muestras con todos los segmentos como padding
            empty = ~map_valid.any(dim=1)  # (B,)

            if empty.any():
                map_valid[empty, 0] = True
                map_feats[empty, 0, :] = 0.0

            map_tokens = self.map_encoder(map_feats)  # (B, M, 256)

            # True = padding
            map_key_padding_mask = ~map_valid

            if return_attn:
                agent_map, attn_w = self.agent_map_net(actors_history, map_tokens, map_key_padding_mask, return_attn=True)
            else:
                agent_map = self.agent_map_net(actors_history, map_tokens, map_key_padding_mask)

            agent_agent = self.map_fusion(
                torch.cat([agent_agent, agent_map], dim=-1)
            )

        agent_agent_gap = self.pooling(agent_agent)

        # =====================================================
        #  prior (fixed or learned)
        # =====================================================
        if z is None:
            if prior == "learned" and self.use_prior:
                priori = self.priori_distribution(agent_agent_gap)  # (B,1,64)
                mu_p, logvar_p = priori.chunk(2, dim=-1)            # (B,1,32)
                mu_p = mu_p.squeeze(1)                              # (B,32)
                logvar_p = logvar_p.squeeze(1)                      # (B,32)
                std = torch.exp(0.5 * logvar_p)

                eps = torch.randn(B, num_samples, latent_dim, device=device)
                z = mu_p[:, None, :] + eps * std[:, None, :]        # (B,num_samples,32)
            else:
                z = torch.randn(B, num_samples, latent_dim, device=device)
        else:
            if z.dim() == 2:
                z = z.unsqueeze(1)
            if z.shape[0] != B:
                raise ValueError(f"z batch mismatch: expected {B}, got {z.shape[0]}")
            if z.shape[-1] != latent_dim:
                raise ValueError(f"z latent_dim mismatch: expected {latent_dim}, got {z.shape[-1]}")
            num_samples = z.shape[1]

        # =====================================================
        # Concatenate z with encoded history for ego
        # =====================================================
        agent_agent_gap_expanded = agent_agent_gap.expand(-1, num_samples, -1)  # (B, num_samples, 256)

        conditionated_encoded = torch.cat(
            [agent_agent_gap_expanded, z],
            dim=-1
        )  # (B, num_samples, 288)

        # =====================================================
        #  Decode ego plan for each sample
        # =====================================================
        plans_list = []
        weights_list = []

        for k in range(num_samples):
            cond_k = conditionated_encoded[:, k, :]              # (B, 288)
            plan_k, w_k = self.ego_decoder(cond_k)               # plan_k: (B, T, 2)
            plans_list.append(plan_k.unsqueeze(1))               # (B,1,T,2)
            weights_list.append(w_k.unsqueeze(1))                # (B,1,...) 

        plans = torch.cat(plans_list, dim=1)                     # (B, num_samples, T, 2)
        cost_function_weights = torch.cat(weights_list, dim=1)   # (B, num_samples, ...)

        # =====================================================
        #  Prepare neighbor tokens
        # =====================================================
        neighbor_tokens = agent_agent[:, :, 1:, :]   
        # esperado: (B,1,N,256)

        if neighbor_tokens.shape[1] == 1 and num_samples > 1:
            neighbor_tokens = neighbor_tokens.expand(-1, num_samples, -1, -1)   # (B,num_samples,N,256)

        z_neighbors = z.unsqueeze(2).expand(-1, -1, N, -1)  # (B,num_samples,N,32)

        neighbor_conditioned = torch.cat([neighbor_tokens, z_neighbors], dim=-1)  # (B,num_samples,N,288)

        current_state_neighbors = neighbors[:, :, -1, :6]  # (B,N,feat_dim)

        # =====================================================
        #  Decode neighbor futures for each sample
        # =====================================================
        pred_list = []
        for k in range(num_samples):
            neigh_cond_k = neighbor_conditioned[:, k, :, :]                 # (B,N,288)
            pred_k = self.neighbor_decoder(neigh_cond_k, current_state_neighbors)  # (B,N,T,2)
            pred_list.append(pred_k.unsqueeze(1))                           # (B,1,N,T,2)

        predictions = torch.cat(pred_list, dim=1)  # (B,num_samples,N,T,2)

        if return_attn:
            return plans, predictions, cost_function_weights, z, attn_w
        return plans, predictions, cost_function_weights, z
    
    """==================================
            INFERENCE PREDICTION
    ==================================="""
    @torch.no_grad()
    def inference_prediction(self, agents, agent_mask, num_samples=20, prior="fixed"):

        B, A, Tobs, Fdim = agents.shape
        K = num_samples

        # Encode histories
        flat_agents = agents.reshape(B * A, Tobs, Fdim)
        flat_embeddings = self.pedestrian_net(flat_agents)
        actor_embeddings = flat_embeddings.view(B, A, self.embed_dim)

        padding_mask = ~agent_mask.bool()

        # Agent-agent interaction
        agent_agent = self.agent_agent_net(actor_embeddings, padding_mask)

        # Agent2AgentVAE devuelve (B,1,A,E)
        agent_agent = agent_agent[:, 0]        # (B,A,E)
        agent_agent = agent_agent.masked_fill(padding_mask[:, :, None], 0.0)

        # Scene context from valid agents
        valid = agent_mask.float().unsqueeze(-1)        # (B,A,1)
        scene_context = (agent_agent * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)

        # Sample latent z from PRIOR
        if prior == "learned":
            prior_params = self.priori_distribution(scene_context)
            prior_mu, prior_logvar = torch.chunk(prior_params, 2, dim=-1)         # (B,32)

            std = torch.exp(0.5 * prior_logvar)
            eps = torch.randn(B, K, prior_mu.shape[-1], device=agents.device, dtype=agents.dtype)
            z = (prior_mu[:, None, :] + eps * std[:, None, :])

        elif prior == "fixed":
            latent_dim = 32
            z = torch.randn(B, K, latent_dim, device=agents.device, dtype=agents.dtype)

        else:
            raise ValueError(f"prior no soportado: {prior}")

        # Combine agent context + latent
        agent_context = agent_agent[:, None].expand(-1, K, -1, -1)       # (B,K,A,256)

        # Misma escala utilizada durante el entrenamiento
        latent_scale = 3.0
        z_agents = (latent_scale * z)[:, :, None, :].expand(-1, -1, A, -1)
        decoder_input = torch.cat([agent_context, z_agents], dim=-1)     # (B,K,A,288)

        # Decode futures
        current_state = agents[:, :, -1, :6]        # (B,A,6)
        predictions_list = []

        for k in range(K):
            decoder_input_k = decoder_input[:, k, :, :]            # (B,A,288)
            pred_k = self.neighbor_decoder(decoder_input_k, current_state)      # (B,A,T,2)
            predictions_list.append(pred_k.unsqueeze(1))

        predictions = torch.cat(predictions_list, dim=1)       # (B,K,A,T,2)
        predictions = predictions.masked_fill(padding_mask[:, None, :, None, None], 0.0)

        return predictions
    
    """==================================
            INFERENCE VANILLA
    ==================================="""
    @torch.no_grad()
    def inference_vanilla(self, ego, neighbors, map_segments=None, map_mask=None, z=None,
                          num_samples=20, prior="fixed", return_attn: bool = False,):

        device = ego.device
        B = ego.shape[0]
        N = self._num_neighbors
        latent_dim = 32

        # Encode history
        ego_embed_history = self.pedestrian_net(ego)
        neighbor_embeds_history = torch.stack([self.pedestrian_net(neighbors[:, i]) for i in range(N)], dim=1)
        actors_history = torch.cat([ego_embed_history.unsqueeze(1), neighbor_embeds_history], dim=1)
        
        # Masks
        ego_mask = torch.zeros(B, 1, dtype=torch.bool, device=device)
        neighbor_last = neighbors[:, :, -1, :]
        neighbor_mask = (neighbor_last[:, :, 6] == 0)

        actor_mask = torch.cat([ego_mask, neighbor_mask], dim=1)

        # Agent-Agent
        agent_agent = self.agent_agent_net(actors_history, actor_mask)

        # Map
        attn_w = None

        if (self.use_map and map_segments is not None and map_mask is not None and map_mask.any()):
            map_feats = map_segments.clone()
            map_valid = map_mask.bool().clone()

            empty = ~map_valid.any(dim=1)

            if empty.any():
                map_valid[empty, 0] = True
                map_feats[empty, 0, :] = 0.0

            map_tokens = self.map_encoder(map_feats)
            map_key_padding_mask = ~map_valid

            if return_attn:
                agent_map, attn_w = self.agent_map_net(actors_history, map_tokens, map_key_padding_mask, 
                                                       return_attn=True)
            else:
                agent_map = self.agent_map_net(actors_history, map_tokens, map_key_padding_mask)

            agent_agent = self.map_fusion(torch.cat([agent_agent, agent_map], dim=-1))

        # Scene context
        agent_agent_gap = self.pooling(agent_agent)        # (B,1,256)

        # Sample z from prior
        if z is None:

            if (prior == "learned" and self.use_prior):

                priori = self.priori_distribution(agent_agent_gap)
                mu_p, logvar_p = priori.chunk(2, dim=-1)
                mu_p = mu_p.squeeze(1)
                logvar_p = logvar_p.squeeze(1)

                std = torch.exp(0.5 * logvar_p)
                eps = torch.randn(B, num_samples, latent_dim, device=device)

                z = (mu_p[:, None, :] + eps * std[:, None, :])

            else:

                z = torch.randn(B, num_samples, latent_dim, device=device)

        else:

            if z.dim() == 2:
                z = z.unsqueeze(1)

            if z.shape[0] != B:
                raise ValueError(
                    f"z batch mismatch: "
                    f"expected {B}, got {z.shape[0]}")

            if z.shape[-1] != latent_dim:
                raise ValueError(
                    f"z latent_dim mismatch: "
                    f"expected {latent_dim}, "
                    f"got {z.shape[-1]}") 

            num_samples = z.shape[1]

        # Condition scene context with K latents
        agent_agent_gap_expanded = (agent_agent_gap.expand(-1, num_samples, -1))      # (B,K,256)
        conditionated_encoded = torch.cat([agent_agent_gap_expanded, z], dim=-1)      # (B,K,288)

        # Decode K ego plans
        plans_list = []
        weights_list = []

        for k in range(num_samples):

            cond_k = (conditionated_encoded[:, k, :])            # (B,288)
            plan_k, w_k = self.ego_decoder(cond_k)            # plan_k: (B,T,2)
            plans_list.append(plan_k.unsqueeze(1))
            weights_list.append(w_k.unsqueeze(1))

        plans = torch.cat(plans_list, dim=1)        # (B,K,T,2)
        cost_function_weights = torch.cat(weights_list, dim=1)      # (B,K,C)

        # NO neighbor_decoder
        if return_attn:
            return (plans, cost_function_weights, z, attn_w,)

        return (plans, cost_function_weights, z,)

if __name__ == "__main__":

    model = PredictorVAE(future_steps=12, task="prediction", use_prior=True)

    B = 2
    A = 50
    Tobs = 8

    agents = torch.randn(B, A, Tobs, 6)
    agent_mask = torch.zeros(B, A, dtype=torch.bool)
    agent_mask[0, :10] = True
    agent_mask[1, :25] = True

    predictions = model.inference_prediction(agents, agent_mask, num_samples=20, prior="learned")

    print("agents:", agents.shape)
    print("agent_mask:", agent_mask.shape)
    print("predictions:", predictions.shape)

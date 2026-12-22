import torch
from torch import nn
import torch.nn.functional as F

NUM_MODES = 20  # número de modos de predicción (futuras posibles trayectorias)

"""
Agent history encoder
Encodes the historical trajectory of a pedestrian using an LSTM network.
In the Predictor class, we create two instances of this encoder (with shared weights),
one for the neighbors and one for the ego agent.
"""
class AgentEncoder(nn.Module):
    def __init__(self, embed_dim):
        super(AgentEncoder, self).__init__()
        self.embed_init= 16
        self.embed_dim = embed_dim
        # First embedding, before passing to LSTM
        self.embedding = nn.Linear(6,self.embed_init)  
        # LSTM with 2 layers
        self.motion    = nn.LSTM(self.embed_init, self.embed_dim, 2, batch_first=True)

    # Return the last hidden state as the encoded feature (B,E).
    def forward(self, inputs):
        # TODO: test different activations here.
        # Apply GELU activation to the embedded features before feeding them into the LSTM
        embedded = nn.GELU()(self.embedding(inputs[:, :, :6]))
        traj, _  = self.motion(embedded)
        output   = traj[:, -1]
        # (B,E,T) → (B,E)
        return output

class MapEncoder(nn.Module):
    def __init__(self, embed_dim):
        super(MapEncoder, self).__init__()
        self.embed_dim = embed_dim
        self.embedding = nn.Linear(4, self.embed_dim)

    def forward(self, inputs):
        # Apply GELU activation to the embedded features
        embedded = nn.GELU()(self.embedding(inputs))
        return embedded

"""Multi-modal transformer module is used for agent2map, so we commented that code , we modified agent2agent to use it as well"""
class MultiModalTransformer(nn.Module):
    def __init__(self, modes, tokens_dim=256, output_dim=256):
        super(MultiModalTransformer, self).__init__()
        self.modes     = modes
        self.attention = nn.ModuleList([nn.MultiheadAttention(tokens_dim, 4, 0.1, batch_first=True) for _ in range(modes)])
        self.ffn = nn.Sequential(nn.LayerNorm(tokens_dim), nn.Linear(tokens_dim, 1024), nn.ReLU(), nn.Dropout(0.1), nn.Linear(1024, output_dim), nn.LayerNorm(output_dim))

    def forward(self, query, key, value, mask=None, return_attn: bool = False):
        attention_output = []
        attn_weights_all = []  # (por modo) cada uno será (B, heads, A, M)

        for i in range(self.modes):
            out_i, w_i = self.attention[i](
                query, key, value,
                key_padding_mask=mask,
                need_weights=return_attn,
                average_attn_weights=False
            )
            attention_output.append(out_i)
            if return_attn:
                attn_weights_all.append(w_i)

        attention_output = torch.stack(attention_output, dim=1)  # (B, modes, A, E)
        output = self.ffn(attention_output)

        if return_attn:
            attn_weights = torch.stack(attn_weights_all, dim=1)  # (B, modes, heads, A, M)
            return output, attn_weights
        else:
            return output

class Agent2Map(nn.Module):
    def __init__(self, modes: int, tokens_dim: int):
        super().__init__()
        self.modes = modes
        self.map_attn = MultiModalTransformer(modes=modes, tokens_dim=tokens_dim, output_dim=tokens_dim)

    def forward(self, agent_tokens, map_tokens, map_padding_mask=None, return_attn: bool = False):
        return self.map_attn(
            agent_tokens, map_tokens, map_tokens,
            mask=map_padding_mask,
            return_attn=return_attn
    )
"""
Agent2Agent uses multimodal transformer to predict multiple future for each scene.
"""
class Agent2Agent(nn.Module):
    def __init__(self, modes: int, tokens_dim: int):
        super(Agent2Agent, self).__init__()
        self.modes = modes

        encoder_layer = nn.TransformerEncoderLayer(d_model=tokens_dim, nhead=4, dim_feedforward=1024, activation='relu', batch_first=True)
        self.interaction_net = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Multi-modal attention to generate multiple interpretations
        self.multimodal = MultiModalTransformer(modes=modes, tokens_dim=tokens_dim, output_dim=tokens_dim)

    def forward(self, inputs, mask=None):
        # (B, A, E)
        encoded = self.interaction_net(inputs, src_key_padding_mask=mask)
        # (B, M, A, E)
        # output = encoded.unsqueeze(1).expand(-1, self.modes, -1, -1).clone()
        query = encoded  # (batch, num_agents, 256)
        output = self.multimodal(query, encoded, encoded, mask)

        return output

"""
Agent2AgentVAE
Module that models the interactions between agents using a transformer encoder.
"""
class Agent2AgentVAE(nn.Module):
    def __init__(self, modes: int, tokens_dim: int):
        super(Agent2AgentVAE, self).__init__()
        self.modes = modes
        
        # Encoder to process interactions between agents
        # TODO: test different numbers of heads, feedforward dimensions, activation functions, number of layers.
        encoder_layer = nn.TransformerEncoderLayer(d_model=tokens_dim, nhead=4, dim_feedforward=1024, activation='relu', batch_first=True)
        self.interaction_net = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
    def forward(self, inputs, mask=None):
        # Encode basic interactions
        encoded = self.interaction_net(inputs, src_key_padding_mask=mask)
        # Expand the encoded features to have a separate version for each mode
        output = encoded.unsqueeze(1).expand(-1, self.modes, -1, -1)  # (B,M,N,E)
        return output

class AgentDecoder(nn.Module):

    def __init__(self, future_steps, token_dims, num_modes=NUM_MODES, predict_positions=False,):
        super().__init__()

        self._future_steps = future_steps
        self._num_modes = num_modes
        self._predict_positions = predict_positions

        self.decode = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(token_dims, 128),
            nn.ELU(),
            nn.Linear(128, 128),
            nn.ELU(),
            nn.Linear(128, future_steps * 2),
        )

    def transform(self, prediction, current_state, dt: float = 0.4,):
        """
        prediction: (B,M,A,T,2)
        current_state: (B,A,F)
        """
        if self._predict_positions:
            return prediction

        state0 = (current_state[:, :, 0:2].unsqueeze(1).unsqueeze(3))   # (B,1,A,1,2)

        states = (state0 + torch.cumsum(prediction * dt, dim=3,))

        return states

    def forward(self, agent_agent, current_state,):
        """
        agent_agent: (B,M,A,E)
        current_state: (B,A,F)
        """
        B, M, A, _ = agent_agent.shape

        decoded = self.decode(agent_agent).view(B, M, A, self._future_steps, 2)

        trajs = self.transform(decoded, current_state,)

        return trajs


class PlanDecoder(nn.Module):
    def __init__(self, future_steps, token_dims, num_modes=NUM_MODES, num_cost_weights=7, contextual_cost_weights=False):
        super(PlanDecoder, self).__init__()
        self._future_steps = future_steps
        self._num_modes    = num_modes
        self.interm_dim    = 256
        self._num_cost_weights = num_cost_weights
        self.contextual_cost_weights = contextual_cost_weights

        # Output control variables (acceleration and direction change) instead of trajectories
        self.control = nn.Sequential(nn.Dropout(0.1), nn.Linear(token_dims, self.interm_dim), nn.ELU(), nn.Linear(self.interm_dim, future_steps*2))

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

        # Dummy input fijo (no es parámetro, solo valor constante de relleno)
        self.register_buffer('dummy_input', torch.ones(1, 1, dtype=torch.float32))

    def forward(self, agent_agent):
        B = agent_agent.shape[0]

        # Generate control variables for num_modes modes
        actions = self.control(agent_agent).view(-1, self._num_modes, self._future_steps, 2)

        if self.contextual_cost_weights:
            context = agent_agent.mean(dim=1)  # (B, 256)
            raw_weights = self.cost_mlp(context)
        else:
            raw_weights = self.cost_mlp(self.dummy_input)
            raw_weights = raw_weights.expand(B, -1)

        cost_function_weights = F.softplus(raw_weights) + 1e-3

        return actions, cost_function_weights

"""Score module"""

class Score(nn.Module):
    def __init__(self, num_modes, tokens_dim):
        super(Score, self).__init__()
        self._num_modes = num_modes
        self.decode = nn.Sequential(nn.Dropout(0.1), nn.Linear(tokens_dim, 128), nn.ELU(), nn.Linear(128, 1))

    def forward(self, agent_agent, agent_mask=None,):
        """
        agent_agent: (B,M,A,E)

        agent_mask: (B,A)
            True = agente válido
            False = padding
        """

        if agent_mask is not None:

            valid = agent_mask[:, None, :, None]
            # (B,1,A,1)
            masked_features = agent_agent.masked_fill(~valid, float("-inf"),)
            agent_pooled = torch.max(masked_features, dim=2,)[0]

        else:

            agent_pooled = torch.max(agent_agent, dim=2,)[0]
        scores = self.decode(agent_pooled).squeeze(-1)

        return scores


class Predictor(nn.Module):
    # Constructor
    def __init__(self, future_steps, embed_dim=256, num_neighbors=10, num_modes=NUM_MODES, predict_positions=False, use_map : bool = False, contextual_cost_weights=False, task="joint",
                 ):
        super(Predictor, self).__init__()

        if task not in {"joint", "prediction", "vanilla",}:
            raise ValueError(f"task no soportado: {task}")

        self.task = task

        self.use_map = use_map  
        self._future_steps  = future_steps
        self._num_neighbors = num_neighbors
        self._num_modes     = num_modes
        self.embed_dim      = embed_dim
        self.num_modes = num_modes
        num_cost_weights = 8 if self.use_map else 7

        # =====================================================
        # Shared modules
        # =====================================================

        self.pedestrian_net = AgentEncoder(embed_dim=self.embed_dim)
        self.agent_agent_net = Agent2Agent(modes=num_modes, tokens_dim=embed_dim)
        self.score = Score(num_modes=num_modes, tokens_dim=embed_dim)

        # =====================================================
        # Optional modules according to task
        # =====================================================

        self.plan_net = None
        self.predict = None

        # Prediction-only no usa mapa
        if self.task == "prediction" and self.use_map:
            raise ValueError("task='prediction' no utiliza mapa.")

        # Ego decoder
        if self.task in ["joint", "vanilla"]:

            num_cost_weights = (8 if self.use_map else 7)

            self.plan_net = PlanDecoder(
                future_steps=self._future_steps,
                token_dims=embed_dim,
                num_modes=num_modes,
                num_cost_weights=num_cost_weights,
                contextual_cost_weights=contextual_cost_weights,
            )

        # Pedestrian decoder
        if self.task in ["joint", "prediction"]:

            self.predict = AgentDecoder(
                future_steps=self._future_steps,
                token_dims=embed_dim,
                num_modes=num_modes,
                predict_positions=predict_positions,
            )

        # Map modules
        if self.use_map:

            self.map_encoder = MapEncoder(embed_dim=self.embed_dim)
            self.agent_map_net = Agent2Map(modes=num_modes, tokens_dim=embed_dim,)
            self.map_fusion = nn.Linear(self.embed_dim * 2, self.embed_dim)
    

    def forward(
        self,
        *args,
        **kwargs,
    ):

        if self.task == "joint":
            return self.forward_joint(*args, **kwargs)
        elif self.task == "prediction":
            return self.forward_prediction(*args, **kwargs)
        elif self.task == "vanilla":
            return self.forward_vanilla(*args, **kwargs)

        raise RuntimeError(f"task inválido: {self.task}")

    """===============================
              FORWARD JOINT
    ==============================="""
    def forward_joint(self, ego, neighbors, map_segments=None, map_mask=None, return_attn: bool = False):
        """
        ego:       (B, T_obs, feat_dim)          
        neighbors: (B, num_neighbors, T_obs, feat_dim)
        """
        B = ego.shape[0]

        ego_embed = self.pedestrian_net(ego)  # (B, 256)

        # (B, num_neighbors, 256)
        neighbor_embeds = torch.stack([self.pedestrian_net(neighbors[:, i]) for i in range(self._num_neighbors)], dim=1)  

        actors = torch.cat([ego_embed.unsqueeze(1), neighbor_embeds], dim=1)

        device = ego.device

        ego_mask = torch.zeros(B, 1, dtype=torch.bool, device=device)  # (B,1)
        neighbor_last = neighbors[:, :, -1, :]             # (B, N, feat_dim)
        neighbor_mask = (neighbor_last[:, :, 6] == 0)      # (B, N)  True = ausente (flag==0)
        actor_mask = torch.cat([ego_mask, neighbor_mask], dim=1)  # (B, 1+N)
        agent_agent = self.agent_agent_net(actors, actor_mask)
        
        attn_w = None  # por si no usamos mapa o no pedimos attn

        if self.use_map and (map_segments is not None) and (map_mask is not None) and map_mask.any():

            # (B, M, 4) = [x1, y1, x2, y2]
            map_feats = map_segments.clone()
            map_valid = map_mask.bool().clone()

            # Previene NaN en MultiheadAttention por los padding
            empty = ~map_valid.any(dim=1)  # (B,)

            if empty.any():
                map_valid[empty, 0] = True
                map_feats[empty, 0, :] = 0.0

            map_tokens = self.map_encoder(map_feats)  # (B, M, 256)

            # PyTorch key_padding_mask: True = PAD
            map_key_padding_mask = ~map_valid  # (B, M)

            if return_attn:
                agent_map, attn_w = self.agent_map_net(actors, map_tokens, map_key_padding_mask, return_attn=True)
            else:
                agent_map = self.agent_map_net(actors, map_tokens, map_key_padding_mask)

            agent_agent = self.map_fusion(torch.cat([agent_agent, agent_map], dim=-1))

        ego_modes = agent_agent[:, :, 0, :]  
        plans, cost_function_weights = self.plan_net(ego_modes)
        current_state_neighbors = neighbors[:, :, -1, :6]
        # agent_agent[:, :, 1:] → (B, num_modes, num_neighbors, 256)
        predictions = self.predict(agent_agent[:, :, 1:], current_state_neighbors)
        # predictions: (B, num_modes, num_neighbors, future_steps, 3)
        actor_valid_mask = ~actor_mask

        scores = self.score(agent_agent, actor_valid_mask,)  # (B, num_modes) = (B, 3)

        if return_attn:
            return plans, predictions, scores, cost_function_weights, attn_w
        return plans, predictions, scores, cost_function_weights
    
    """===============================
              FORWARD PREDICTION
    ==============================="""
    def forward_prediction(self, agents, agent_mask,):
        """
        agents: (B,N,Tobs,Fdim) Fdim = 6
        agent_mask: (B,N)   --   True = agente válido   --    False = padding
        """

        B, N, Tobs, Fdim = agents.shape

        # Encode all agents
        flat_agents = agents.reshape(B * N, Tobs, Fdim,)
        flat_embeddings = self.pedestrian_net(flat_agents)
        actor_embeddings = flat_embeddings.view(B, N, self.embed_dim,)

        # Mask for padding agents (True = padding)
        padding_mask = ~agent_mask.bool()

        # Agent-agent interaction
        agent_agent = self.agent_agent_net(actor_embeddings, padding_mask,)
        agent_agent = agent_agent.masked_fill(padding_mask[:, None, :, None], 0.0,)

        # Last observed state
        current_state = agents[:, :, -1, :6]

        # Decode trajectories
        predictions = self.predict(agent_agent, current_state,)

        predictions = predictions.masked_fill(padding_mask[:, None, :, None, None], 0.0,)

        # Mode scores
        scores = self.score(agent_agent, agent_mask,)

        return predictions, scores

    """===============================
              FORWARD VANILLA
    ==============================="""
    def forward_vanilla(self, ego, neighbors, map_segments=None, map_mask=None, return_attn: bool = False,):
        
        B = ego.shape[0]

        # Encode ego + neighbors
        ego_embed = self.pedestrian_net(ego)
        neighbor_embeds = torch.stack([self.pedestrian_net(neighbors[:, i]) for i in range(self._num_neighbors)],
                                       dim=1)
        actors = torch.cat([ego_embed.unsqueeze(1), neighbor_embeds], dim=1,)

        # Masks
        device = ego.device
        ego_mask = torch.zeros(B, 1, dtype=torch.bool, device=device,)
        neighbor_last = neighbors[:, :, -1, :]
        neighbor_mask = (neighbor_last[:, :, 6] == 0)
        actor_mask = torch.cat([ego_mask, neighbor_mask], dim=1,)

        # Agent-Agent
        agent_agent = self.agent_agent_net(actors, actor_mask,)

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
                agent_map, attn_w = self.agent_map_net(actors, map_tokens, map_key_padding_mask, 
                                                       return_attn=True,)
            else:
                agent_map = self.agent_map_net(actors, map_tokens,  map_key_padding_mask,)

            agent_agent = self.map_fusion(torch.cat([agent_agent, agent_map], dim=-1))

        # Ego plans
        ego_modes = agent_agent[:, :, 0, :]        # (B, M, 256)
        plans, cost_function_weights = self.plan_net(ego_modes)        # plans: (B, M, T, 2)

        # Mode scores
        actor_valid_mask = ~actor_mask
        scores = self.score(agent_agent, actor_valid_mask,)        # (B, M)

        if return_attn:
            return (plans,scores, cost_function_weights, attn_w,)

        return (plans, scores, cost_function_weights,)

if __name__ == "__main__":

    model = Predictor(future_steps=12, task="prediction",  num_modes=5,)

    B = 2
    A = 50
    Tobs = 8

    agents = torch.randn(B, A, Tobs, 6,)
    agent_mask = torch.zeros(B, A, dtype=torch.bool,)
    # muestra 0: 10 peatones
    agent_mask[0, :10] = True
    # muestra 1: 25 peatones
    agent_mask[1, :25] = True
    predictions, scores = model(agents, agent_mask=agent_mask,)

    print("agents:", agents.shape)
    print("agent_mask:", agent_mask.shape)
    print("predictions:", predictions.shape)
    print("scores:", scores.shape)

    print("Model Params:", sum(p.numel() for p in model.parameters()))

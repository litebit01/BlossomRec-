# -*- coding: UTF-8 -*-
# @Author  : Homework

""" BlossomRec
Reference:
	"BlossomRec: Block-level Fused Sparse Attention Mechanism for Sequential Recommendations"
	WWW 2026.
Note:
	LTIS (Long-Term Interest Selection): block-level importance selection
	STIS (Short-Term Interest Selection): power-law sparse mask
	Gate: learnable fusion of LTIS and STIS outputs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from models.BaseModel import SequentialModel
from models.BaseImpressionModel import ImpressionSeqModel


class BlossomAttention(nn.Module):
	"""Block-level Fused Sparse Attention: LTIS + STIS + Gate"""
	def __init__(self, d_model, n_heads, n_blocks, topk_blocks, short_window, dropout=0.1):
		super().__init__()
		self.d_model = d_model
		self.n_heads = n_heads
		self.d_k = d_model // n_heads
		self.n_blocks = n_blocks
		self.topk_blocks = topk_blocks
		self.short_window = short_window

		self.Wq = nn.Linear(d_model, d_model)
		self.Wk = nn.Linear(d_model, d_model)
		self.Wv = nn.Linear(d_model, d_model)
		self.Wo = nn.Linear(d_model, d_model)

		self.temp = nn.Parameter(torch.tensor(1.0))
		self.gate = nn.Linear(d_model * 2, d_model)
		self.dropout = nn.Dropout(dropout)

	def head_split(self, x):
		new_shape = x.size()[:-1] + (self.n_heads, self.d_k)
		return x.view(*new_shape).transpose(1, 2)

	def forward(self, x, history):
		"""x: [B, L, D], history: [B, L] (0=padding)"""
		B, L, D = x.shape
		H = self.n_heads
		DH = self.d_k
		dev = x.device

		Q = self.head_split(self.Wq(x))
		K = self.head_split(self.Wk(x))
		V = self.head_split(self.Wv(x))
		scale = DH ** -0.5

		# ---------- block 划分 ----------
		block_size = max(1, L // self.n_blocks)
		block_start, block_end = [], []
		for s in range(0, L, block_size):
			e = min(s + block_size, L)
			block_start.append(s)
			block_end.append(e)
		nB = len(block_start)

		key_to_block = torch.zeros(L, dtype=torch.long, device=dev)
		for bi, (bs, be) in enumerate(zip(block_start, block_end)):
			key_to_block[bs:be] = bi

		block_K = torch.stack(
			[K[:, :, bs:be, :].mean(dim=2) for bs, be in zip(block_start, block_end)],
			dim=2)

		# ==================== LTIS ====================
		score = torch.matmul(Q, block_K.transpose(-1, -2)) * scale
		block_end_t = torch.tensor(block_end, device=dev, dtype=torch.float)
		q_pos = torch.arange(L, device=dev, dtype=torch.float)
		allowed = (q_pos.unsqueeze(1) >= block_end_t.unsqueeze(0) - 1)
		score = score.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))

		topk = min(self.topk_blocks, nB)
		topk_idx = torch.topk(score, topk, dim=-1).indices

		selected_block = torch.zeros(B, H, L, nB, device=dev, dtype=torch.bool)
		selected_block.scatter_(-1, topk_idx, True)

		k2b = key_to_block.view(1, 1, 1, L)
		sel_per_key = selected_block.gather(-1, k2b.expand(B, H, L, L))

		causal = torch.tril(torch.ones(L, L, device=dev, dtype=torch.bool))
		pad_mask = (history == 0)
		ltis_mask = sel_per_key & causal.unsqueeze(0).unsqueeze(0)
		ltis_mask = ltis_mask & ~pad_mask.unsqueeze(1).unsqueeze(2)

		attn_ltis = torch.matmul(Q, K.transpose(-1, -2)) * scale
		attn_ltis = attn_ltis.masked_fill(~ltis_mask, float("-inf"))
		attn_ltis = F.softmax(attn_ltis, dim=-1)
		attn_ltis = torch.nan_to_num(attn_ltis, nan=0.0)
		out_ltis = torch.matmul(attn_ltis, V)

		# ==================== STIS ====================
		idx = torch.arange(L, device=dev)
		dist = idx.unsqueeze(1) - idx.unsqueeze(0)
		stis_mask = (dist >= 0) & (dist < self.short_window)
		far_probs = 1.0 / (dist.float() + 1.0).pow(self.temp.clamp(min=0.1))
		stis_mask = stis_mask | ((far_probs > 0.05) & (dist >= self.short_window))

		stis_mask = stis_mask.unsqueeze(0).unsqueeze(0).expand(B, H, L, L)
		stis_mask = stis_mask & causal.unsqueeze(0).unsqueeze(0)
		stis_mask = stis_mask & ~pad_mask.unsqueeze(1).unsqueeze(2)

		attn_stis = torch.matmul(Q, K.transpose(-1, -2)) * scale
		attn_stis = attn_stis.masked_fill(~stis_mask, float("-inf"))
		attn_stis = F.softmax(attn_stis, dim=-1)
		attn_stis = torch.nan_to_num(attn_stis, nan=0.0)
		out_stis = torch.matmul(attn_stis, V)

		# ==================== Gate 融合 ====================
		out_ltis = out_ltis.transpose(1, 2).contiguous().view(B, L, D)
		out_stis = out_stis.transpose(1, 2).contiguous().view(B, L, D)
		g = torch.sigmoid(self.gate(torch.cat([out_ltis, out_stis], dim=-1)))
		return self.dropout(self.Wo(g * out_ltis + (1 - g) * out_stis))


class BlossomRecBlock(nn.Module):
	def __init__(self, d_model, n_heads, n_blocks, topk_blocks, short_window, dropout=0.1):
		super().__init__()
		self.attn = BlossomAttention(d_model, n_heads, n_blocks, topk_blocks, short_window, dropout)
		self.norm1 = nn.LayerNorm(d_model)
		self.norm2 = nn.LayerNorm(d_model)
		self.ff = nn.Sequential(
			nn.Linear(d_model, d_model * 4),
			nn.GELU(),
			nn.Linear(d_model * 4, d_model),
		)

	def forward(self, x, history):
		x = self.norm1(x + self.attn(x, history))
		x = self.norm2(x + self.ff(x))
		return x


class BlossomRecBase(object):
	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--emb_size', type=int, default=64,
							help='Size of embedding vectors.')
		parser.add_argument('--num_layers', type=int, default=1,
							help='Number of attention layers.')
		parser.add_argument('--num_heads', type=int, default=4,
							help='Number of attention heads.')
		parser.add_argument('--n_blocks', type=int, default=4,
							help='Number of blocks for LTIS.')
		parser.add_argument('--topk_blocks', type=int, default=2,
							help='Top-K blocks to keep in LTIS.')
		parser.add_argument('--short_window', type=int, default=5,
							help='STIS short window size.')
		return parser

	def _base_init(self, args, corpus):
		self.emb_size = args.emb_size
		self.max_his = args.history_max
		self.num_layers = args.num_layers
		self.num_heads = args.num_heads
		self.n_blocks = args.n_blocks
		self.topk_blocks = args.topk_blocks
		self.short_window = args.short_window
		self.len_range = torch.from_numpy(np.arange(self.max_his)).to(self.device)
		self._base_define_params()
		self.apply(self.init_weights)

	def _base_define_params(self):
		self.i_embeddings = nn.Embedding(self.item_num, self.emb_size)
		self.p_embeddings = nn.Embedding(self.max_his + 1, self.emb_size)

		self.transformer_block = nn.ModuleList([
			BlossomRecBlock(d_model=self.emb_size, n_heads=self.num_heads,
							n_blocks=self.n_blocks, topk_blocks=self.topk_blocks,
							short_window=self.short_window, dropout=self.dropout)
			for _ in range(self.num_layers)
		])

	def forward(self, feed_dict):
		self.check_list = []
		i_ids = feed_dict['item_id']
		history = feed_dict['history_items']
		lengths = feed_dict['lengths']
		batch_size, seq_len = history.shape

		valid_his = (history > 0).long()
		his_vectors = self.i_embeddings(history)

		# Position embedding
		position = (lengths[:, None] - self.len_range[None, :seq_len]) * valid_his
		pos_vectors = self.p_embeddings(position)
		his_vectors = his_vectors + pos_vectors

		# Blossom sparse attention
		for block in self.transformer_block:
			his_vectors = block(his_vectors, history)
		his_vectors = his_vectors * valid_his[:, :, None].float()

		his_vector = his_vectors[torch.arange(batch_size), lengths - 1, :]
		i_vectors = self.i_embeddings(i_ids)
		prediction = (his_vector[:, None, :] * i_vectors).sum(-1)

		u_v = his_vector.repeat(1, i_ids.shape[1]).view(i_ids.shape[0], i_ids.shape[1], -1)
		i_v = i_vectors

		return {'prediction': prediction.view(batch_size, -1), 'u_v': u_v, 'i_v': i_v}


class BlossomRec(SequentialModel, BlossomRecBase):
	reader = 'SeqReader'
	runner = 'BaseRunner'
	extra_log_args = ['emb_size', 'num_layers', 'num_heads', 'n_blocks', 'topk_blocks']

	@staticmethod
	def parse_model_args(parser):
		parser = BlossomRecBase.parse_model_args(parser)
		return SequentialModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		SequentialModel.__init__(self, args, corpus)
		self._base_init(args, corpus)

	def forward(self, feed_dict):
		out_dict = BlossomRecBase.forward(self, feed_dict)
		return {'prediction': out_dict['prediction']}


class BlossomRecImpression(ImpressionSeqModel, BlossomRecBase):
	reader = 'ImpressionSeqReader'
	runner = 'ImpressionRunner'
	extra_log_args = ['emb_size', 'num_layers', 'num_heads']

	@staticmethod
	def parse_model_args(parser):
		parser = BlossomRecBase.parse_model_args(parser)
		return ImpressionSeqModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		ImpressionSeqModel.__init__(self, args, corpus)
		self._base_init(args, corpus)

	def forward(self, feed_dict):
		return BlossomRecBase.forward(self, feed_dict)

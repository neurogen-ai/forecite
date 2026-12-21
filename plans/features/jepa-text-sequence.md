# JEPA text-sequence dataset, loss, and strategy

Status: project implementation plan. This is not part of the `neurogen` 0.15.0
library release. Implement it in the project package that owns the experiment,
custom dataset, custom strategy, and model. It depends on the 0.15.0
`TextSequenceDataset` window helpers and the span-masking module.

## Goal

Train a generative token model with an auxiliary contrastive JEPA objective.

Each original text example produces two or more masked views of the same
content window. The model still predicts the clean next-token target. A CLS
vector is read from each view and trained with InfoNCE so views of the same
example are close and views of different examples in the batch are far apart.

The generative loss stays primary. The JEPA loss is a regularizer that should
improve representation quality and generalisation without replacing token
prediction.

## Non-goals

- Adding a CLS token to the tokenizer. CLS is a model-side parameter vector.
- Changing `TextSequenceDataset.max_len`, target, padding, or cache identity.
- Adding a JEPA dataset or strategy to the `neurogen` library.
- Making the decoder non-causal. The CLS reads the sequence and does not feed
  back into the predicted tokens.
- Replacing token cross entropy with the contrastive loss.

## Library dependencies

The project implementation expects these from 0.15.0:

- `TextSequenceDataset._build_window(idx)` returning a `TextWindow` with the
  padded content window, clean target, padding masks, byte count, id, and a
  boolean `content_slice` over real non-special positions.
- `neurogen.data.datasets.masking.MaskingConfig`
- `neurogen.data.datasets.masking.FixedInt` / `UniformInt` / `GaussianInt`
- `neurogen.data.datasets.masking.apply_span_mask`
- `neurogen.data.datasets.masking.build_span_mask`
- `neurogen.data.datasets.masking.mask_seed` / `mask_rng`
- `neurogen.data.datasets.masking.sample_loci`
- `neurogen.data.datasets.masking.sample_view_loci` / `mask_view`
- `neurogen.data.datasets.masking.validate_mask_token_id`

If the release helper names change, adapt the project imports rather than
copying the base dataset `__getitem__`.

## Data contract

### Dataset item

```python
class JepaTextItem(NamedTuple):
    id: Tensor          # scalar row id
    x: Tensor           # (V, T), masked token ids
    mask: Tensor        # (V, T), true for real tokens including <mask>
    masked: Tensor      # (V, T), true only where <mask> replaced content
    y: Tensor           # (T,), clean next-token target
    target_mask: Tensor # (T,), true for real target positions
    n_bytes: Tensor     # scalar, optional
```

`V` is the configured number of views. `T` is the existing `max_len` content
length. The dataset does not append CLS. The model owns CLS.

### Collate

Use `torch.utils.data.default_collate`. No custom collate function is needed.

```python
batch.x.shape        # (B, V, T)
batch.mask.shape     # (B, V, T)
batch.masked.shape   # (B, V, T)
batch.y.shape        # (B, T)
batch.target_mask.shape  # (B, T)
batch.id.shape       # (B,)
```

The leading axis stays the base example count. `B` examples run `B*V` sequences
through the encoder.

### Dataset subclass

```python
class JepaTextSequenceDatasetConfig(TextSequenceDatasetConfig):
    view_masking: list[MaskingConfig]
    disjoint_views: bool = True
```

```python
@component
class JepaTextSequenceDataset(TextSequenceDataset):
    config = JepaTextSequenceDatasetConfig

    def __getitem__(self, idx: int) -> JepaTextItem:
        window = self._build_window(idx)
        ...
```

Implementation rules:

- Call `_build_window` once per item. Do not call the base `__getitem__` twice.
- Both views reuse the same truncation window and the same clean target.
- Apply masking only to `window.content_slice`.
- Never mask BOS, EOS, padding, or any future special token.
- Keep `mask` true for every masked position.
- `masked` is separate from `mask`.
- Compute `y` from the clean raw row, not from the masked view.
- `__len__` is inherited and returns the base row count.
- `set_epoch` is inherited and drives the deterministic mask seed.
- `with_config` and `with_window` return `type(self)` and preserve `masking`.
- The dataset reuses the base IPC cache. Masking is post-cache. Do not add mask
  fields to the cache manifest.
- Override `_cache_manifest` to call `cache_manifest` with
  `dataset_class=TextSequenceDataset.__name__` and extend
  `exclude=CACHE_EXCLUDE | {"view_masking", ...}` for JEPA's post-cache mask
  fields, so the subclass fingerprints the base `TextSequenceDataset` frame. Do
  not share a cache across different source columns, filters, or row sets.

### Masking configuration

The library masking module is single-view. JEPA owns the number of views and
the per-view masking configs, then invokes the module once per view. Each view
config controls the number of loci, width, distribution, seed, and safety floor:

```python
VIEW_MASKING = [
    MaskingConfig(
        n_loci=2,
        width=UniformInt(low=8, high=24),
        mask_token_id=MASK_TOKEN_ID,
        seed=SEED,
        min_unmasked=4,
        pad_token_id=PAD_TOKEN_ID,
        bos_token_id=BOS_TOKEN_ID,
        eos_token_id=EOS_TOKEN_ID,
    ),
    MaskingConfig(
        n_loci=GaussianInt(mean=3, sd=1),
        width=16,
        mask_token_id=MASK_TOKEN_ID,
        seed=SEED,
        min_unmasked=4,
        pad_token_id=PAD_TOKEN_ID,
        bos_token_id=BOS_TOKEN_ID,
        eos_token_id=EOS_TOKEN_ID,
    ),
]
```

- `n_loci` is sampled once per view call; `width` is sampled once per locus.
- `FixedInt`, `UniformInt` (inclusive integer range), and `GaussianInt`
  (rounded and clamped to `>= 1`, optional `min`/`max`) control both values.
- `min_unmasked` counts total real content positions left unmasked in the view,
  including positions passed as `disallowed`; configured BOS/EOS/PAD ids never
  count and are never masked.
- `allowed`/`disallowed` position masks are the external coordination mechanism.
  Sample spans only inside contiguous eligible runs, never bridging a disallowed
  position.

JEPA composes the view patterns rather than relying on a library mode field:

- disjoint: sample view `v`, pass its masked positions as `disallowed` to view
  `v + 1` so views never overlap.
- asymmetric: give views different `n_loci`/`width` specs.
- independent: invoke views with the same or different configs without carrying
  `disallowed` positions between them.

The mask seed must be derived from `(seed, epoch, index, view)` with
`mask_seed`/`mask_rng` so a resumed run reproduces the same masks and a new epoch
produces new ones. Do not use worker global RNG.

Suggested JEPA view loop:

```python
window = self._build_window(idx)
views = []
masked_before = torch.zeros_like(window.x, dtype=torch.bool)
for view, view_cfg in enumerate(self.view_masking):
    rng = mask_rng(view_cfg.seed, epoch, idx, view)
    disallowed = masked_before if self.disjoint_views else None
    masked_x, replaced = mask_view(
        window.x,
        view_cfg,
        rng,
        allowed=window.content_slice,
        disallowed=disallowed,
    )
    views.append(masked_x)
    masked_before = masked_before | replaced
```

### Special tokens

- BOS and EOS remain in the dataset as they are today.
- `<mask>` is a real tokenizer token. For the builtin `single_byte` tokenizer it
  is id `259` and `VOCAB_SIZE` is `260`.
- CLS is not a tokenizer token and is not in the dataset. The model owns a
  learned CLS parameter.
- `mask_token_id` must not equal the pad id, BOS id, or EOS id.
- Validate locally with `validate_mask_token_id` (and against the tokenizer when
  one is available) and raise a clear error when the token is missing or
  mismatched. It must not silently mutate the tokenizer after the model is
  built.

## Model interface

The model stays generative. It accepts `(B, V, T)` and returns token logits plus
per-view CLS embeddings.

```python
class JepaOutput(NamedTuple):
    logits: Tensor       # (B, N, T, vocab), N = 1 or V
    embeddings: Tensor   # (B, V, D)
```

### Forward flow

```python
B, V, T = batch.x.shape
flat_x = batch.x.reshape(B * V, T)
flat_mask = batch.mask.reshape(B * V, T)

x = self.embed(flat_x)                       # (B*V, T, D)
cls = self.cls_embedding.expand(B * V, 1, D)
x = torch.cat([x, cls], dim=1)               # (B*V, T+1, D)

cls_mask = torch.ones(B * V, 1, dtype=torch.bool, device=x.device)
attn_mask = torch.cat([flat_mask, cls_mask], dim=1)

hidden = self.encoder(x, attn_mask)          # (B*V, T+1, D)
embeddings = hidden[:, -1]                   # (B*V, D)
embeddings = embeddings.reshape(B, V, D)
```

Rules:

- CLS is appended at the end of the content sequence, after padding. It is a
  learned parameter vector, not a vocabulary id.
- CLS is always real. Its attention-mask entry is true.
- CLS attends to the content. Content tokens do not attend to CLS. Keep the
  decoder causal.
- Do not let CLS query teacher-forced future decoder states. Read it from the
  encoder side, or from a causal decoder state that has not seen future targets.
- Token logits cover the `T` content positions only. Drop or ignore the CLS
  position in the token loss.
- `max_len` stays the content length. The model sequence length is `max_len + 1`.
  Learned positional embeddings must have room for the extra position. Rotary
  or relative position models need no table change.
- If the model uses block pooling or fixed block widths, the extra CLS position
  must be handled explicitly. A general GPT-style model should not need the
  RHLM block geometry.

### Decode selection

The loss config owns whether cross entropy is applied to one view or all views.
The strategy passes that choice to the model so the decoder does not compute
unused views.

```python
decode_views = "first" if loss_cfg.ce_views == "first" else "all"
out = model(batch, decode_views=decode_views)
```

- `ce_views="first"` returns `logits` shaped `(B, 1, T, vocab)`.
- `ce_views="all"` returns `logits` shaped `(B, V, T, vocab)`.

This keeps the JEPA loss on all views while allowing the generative loss to run
on one view or all views.

## Loss

Use a composite loss so the CE and JEPA terms stay separately loggable.

```python
class JepaTextLossConfig(BaseModel):
    lambda_jepa: float = 1.0
    ce_views: Literal["first", "all"] = "first"
    temperature: float = 0.07
    symmetric: bool = True
    multi_positive: bool = True
```

```python
@component
class JepaTextLoss(nn.Module):
    def forward(self, output: JepaOutput, batch: JepaTextBatch) -> Tensor:
        ce = self.ce_loss(output.logits, batch)
        jepa = self.jepa_loss(output.embeddings, batch)
        self.last_ce = ce.detach()
        self.last_jepa = jepa.detach()
        return ce + self.config.lambda_jepa * jepa
```

### CE term

- If `ce_views="first"`, use `output.logits[:, 0]` and `batch.y`.
- If `ce_views="all"`, use every view's logits and the shared clean target,
  then average the per-view CE.
- Respect `batch.target_mask`.
- Ignore padding and the CLS position.
- Keep the CE weight at or near its normal value. The JEPA term is auxiliary.

### JEPA term

InfoNCE over normalized CLS embeddings:

```python
z = F.normalize(output.embeddings, dim=-1)   # (B, V, D)
z = z.reshape(B * V, D)
logits = z @ z.T / temperature
```

Build the positive mask from the base example index:

- For `V=2`, the positive for view 0 of example `i` is view 1 of example `i`.
- For `V>2`, every other view of the same example is a positive.
- Exclude the anchor itself from the denominator.
- If `symmetric`, apply cross entropy in both directions.
- If duplicate texts exist in a batch, optionally exclude same-id or same-hash
  pairs from the negatives. Otherwise they become false negatives.

The all-view matrix is preferred because it gives more negatives than a simple
cross-view `B x B` matrix. With small batches, use a larger batch or a memory
queue. Gradient accumulation does not add negatives.

### Choosing `ce_views`

`ce_views="first"` is the default. It keeps decoder memory and compute low while
the JEPA loss still sees every view.

`ce_views="all"` trains generation on every masked view. It may improve
robustness to masking but costs `V` times the decoder work. Make this a loss
config switch and compare both in the first ablation.

## Strategy

Create a project `JepaTextSequenceStrategy` that subclasses `BaseStrategy` or
wraps the existing text strategy. Do not reuse `TextSequenceStrategy` unchanged.
Its metric helpers assume `batch.mask` and `batch.y` are `(B, T)`, not
`(B, V, T)`.

Responsibilities:

- Move the multi-view batch to the device.
- Read `ce_views` from the loss config and pass `decode_views` to the model.
- Compute the composite loss.
- Log `train_loss`, `train_ce`, `train_jepa`, positive cosine, negative cosine,
  cosine gap, retrieval at 1, and effective rank.
- Compute validation metrics without gradients.
- Keep text metrics such as perplexity and token accuracy on view 0 only, if
  they are still wanted.
- Count base examples for progress and batch-size resolution. `batch.x.shape[0]`
  is still `B`.

Expected step:

```python
batch = move_to_device(batch)
out = model(batch, decode_views=self.decode_views)
loss = self.loss_fn(out, batch)
loss.backward()
```

## HF tokenizer setup

The builtin `single_byte` tokenizer ships with `<mask>`. An HF tokenizer may
not. The project must resolve this before model construction.

Required order:

1. Load the tokenizer.
2. Find or add the mask token.
3. Build or resize the model to the tokenizer vocabulary size.
4. Pass the final `mask_token_id` to the dataset config.

Recommended helper in project code:

```python
def ensure_mask_token(tokenizer) -> tuple[int, bool]:
    if tokenizer.mask_token_id is not None:
        return tokenizer.mask_token_id, False

    tokenizer.add_special_tokens({"mask_token": "<mask>"})
    return tokenizer.mask_token_id, True
```

Caller:

```python
tokenizer = load_tokenizer(TOKENIZER_NAME)
mask_id, added = ensure_mask_token(tokenizer)

model = build_model(vocab_size=len(tokenizer), ...)
if added:
    model.resize_token_embeddings(len(tokenizer))
```

Rules:

- Do this before training and before loading weights that were saved with the
  resized vocabulary.
- Save the modified tokenizer if another process or a later run reloads it.
  Use `tokenizer.save_pretrained(path)` and reference the artifact with
  `local:<name>` or `hf:<path>`.
- Do not add the token inside `__getitem__`. It runs in DataLoader workers, can
  run after the model is built, and would not resize the model embeddings.
- The dataset or strategy should validate `tokenizer.mask_token_id` against
  the configured view masking `mask_token_id` using `validate_mask_token_id` and
  raise when it is missing or mismatched. It should not mutate the tokenizer.
- A custom tokenizer artifact is only required when the added token must survive
  a reload, when the base tokenizer rejects added special tokens, or when the
  project needs byte-level control. For most HF fast tokenizers,
  `add_special_tokens` plus embedding resize is enough.
- If the tokenizer already has a usable mask token, such as a BERT tokenizer,
  use it. Check that it is not the pad or EOS id and that the model reserves an
  embedding for it.

## Configuration sketch

```python
VIEW_MASKING = [
    MaskingConfig(
        n_loci=2,
        width=UniformInt(low=8, high=24),
        mask_token_id=MASK_TOKEN_ID,
        seed=SEED,
        min_unmasked=4,
        pad_token_id=PAD_TOKEN_ID,
        bos_token_id=BOS_TOKEN_ID,
        eos_token_id=EOS_TOKEN_ID,
    ),
    MaskingConfig(
        n_loci=GaussianInt(mean=3, sd=1),
        width=16,
        mask_token_id=MASK_TOKEN_ID,
        seed=SEED,
        min_unmasked=4,
        pad_token_id=PAD_TOKEN_ID,
        bos_token_id=BOS_TOKEN_ID,
        eos_token_id=EOS_TOKEN_ID,
    ),
]

DATASET = JepaTextSequenceDatasetConfig(
    **base_dataset_kwargs,
    view_masking=VIEW_MASKING,
)

LOSS = JepaTextLossConfig(
    lambda_jepa=1.0,
    ce_views="first",
    temperature=0.07,
    symmetric=True,
    multi_positive=True,
)
```

## Tests

Dataset:

- item `x`, `mask`, `masked` shapes are `(V, T)`
- both views share the same `y` and `target_mask`
- disjoint view composition via `disallowed` produces different, non-overlapping masks
- independent and asymmetric view configs produce the expected differences
- no BOS, EOS, padding, or reserved position is masked
- `mask` stays true on masked positions
- `masked` is false on padding and specials
- the clean target is unchanged by masking
- `set_epoch` changes masks and a repeated index reproduces them
- the subclass reuses the base cache

Batch and collate:

- default collate returns `(B, V, T)` and `(B, T)`
- `id` returns `(B,)`

Model:

- output embeddings are `(B, V, D)`
- logits are `(B, 1, T, vocab)` for `ce_views="first"`
- logits are `(B, V, T, vocab)` for `ce_views="all"`
- CLS position is excluded from token logits and CE
- positional capacity covers `max_len + 1`

Loss:

- identical views give low InfoNCE
- shuffled views give high InfoNCE
- `ce_views="first"` and `"all"` both produce finite losses
- temperature and symmetric switches behave as expected
- duplicate-id false negatives can be excluded

Tokenizer:

- builtin tokenizer has mask id `259` and length `260`
- HF tokenizer without a mask token raises a clear validation error
- `validate_mask_token_id` rejects missing/mismatched tokenizer mask ids
- `ensure_mask_token` adds the token, and model resize matches `len(tokenizer)`
- saved and reloaded tokenizer keeps the mask id

Training:

- one tiny end-to-end step updates shared encoder weights from both CE and JEPA
- validation runs without gradients
- effective rank and positive-negative gap are logged

## Rollout

1. Implement the dataset subclass against the 0.15.0 helpers.
2. Add a tiny overfit test with two examples and two views.
3. Run a short baseline with `lambda_jepa=0` to confirm the generative path is
   unchanged.
4. Run `ce_views="first"` with `lambda_jepa` in `{0.1, 0.5, 1.0}`.
5. Compare `disjoint` and `asymmetric` masks.
6. Compare `ce_views="first"` and `"all"` on a held-out generation metric.
7. Only then consider a learned predictor or EMA target if InfoNCE alone is
   unstable.

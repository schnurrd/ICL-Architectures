import pytest
import torch
import torch.nn as nn
import torch.optim as optim

from pfns.model import encoders, tabular_model
from pfns.model.tabular_model import isolate_torch_rng, TabularModel
from pfns.model.backbones import TransformerBackboneConfig
from torch.nn import CrossEntropyLoss


class SimpleStyleEncoder(nn.Module):
    def __init__(self, ninp):
        super().__init__()
        self.linear = nn.Linear(5, ninp)

    def forward(self, x):
        if x.ndim == 2:
            return self.linear(x)
        elif x.ndim == 3:  # shape: batch size x num_features x style_dim
            return self.linear(x).sum(dim=1)


@pytest.fixture(params=[True, False], ids=["batch_first_True", "batch_first_False"])
def batch_first(request):
    return request.param


@pytest.fixture
def inputs(batch_first):
    train_shape = (4, 10) if batch_first else (10, 4)
    test_shape = (4, 5) if batch_first else (5, 4)
    return {
        "x": torch.randn(*train_shape, 3),
        "y": torch.randn(*train_shape, 1),
        "test_x": torch.randn(*test_shape, 3),
    }


def _small_transformer(batch_first, **kwargs):
    backbone = TransformerBackboneConfig(nhead=2, nhid=64, nlayers=2).create_backbone(
        ninp=32, attention_between_features=True
    )
    return TabularModel(
        transformer_layers=backbone, ninp=32, nhid=64, batch_first=batch_first, **kwargs
    )


def _assert_output_shape(output, inputs, channels=1):
    assert isinstance(output, torch.Tensor)
    assert output.shape == (*inputs["test_x"].shape[:2], channels)


def test_transformer_init():
    """Test basic initialization of the transformer."""
    backbone = TransformerBackboneConfig(nhead=4, nhid=256, nlayers=6).create_backbone(ninp=64, attention_between_features=True)
    transformer = TabularModel(transformer_layers=backbone, ninp=64, nhid=256)

    assert transformer.ninp == 64
    assert transformer.nhid == 256
    assert len(transformer.transformer_layers.layer_stack.layers) == 6


def test_transformer_forward(batch_first, inputs):
    model = _small_transformer(batch_first)
    _assert_output_shape(model(**inputs), inputs)


def test_add_embeddings_normal_rand_vec():
    """Test that add_embeddings adds the same embeddings when using normal_rand_vec."""
    # Create a transformer with normal_rand_vec feature positional embedding
    backbone = TransformerBackboneConfig(nhead=4, nhid=256, nlayers=6).create_backbone(ninp=64, attention_between_features=True)
    transformer = TabularModel(
        transformer_layers=backbone,
        ninp=64,
        nhid=256,
        feature_positional_embedding="normal_rand_vec",
        seed=42,
    )

    # Create two identical zero tensors
    batch_size = 2
    seq_len = 3
    num_groups = 4
    emsize = 64

    x1 = torch.zeros((batch_size, seq_len, num_groups, emsize), device="cpu")
    y1 = torch.zeros((batch_size, seq_len, emsize), device="cpu")

    x2 = torch.zeros((batch_size, seq_len, num_groups, emsize), device="cpu")
    y2 = torch.zeros((batch_size, seq_len, emsize), device="cpu")

    # Add embeddings to both sets of tensors
    x1_out, y1_out = transformer.add_embeddings(
        x1,
        y1,
        num_features=num_groups,
        seq_len=seq_len,
        cache_embeddings=False,
        use_cached_embeddings=False,
    )

    x2_out, y2_out = transformer.add_embeddings(
        x2,
        y2,
        num_features=num_groups,
        seq_len=seq_len,
        cache_embeddings=False,
        use_cached_embeddings=False,
    )

    # Check that the embeddings are the same
    assert torch.allclose(
        x1_out, x2_out
    ), "Embeddings added to x should be identical with the same seed"
    assert torch.allclose(
        y1_out, y2_out
    ), "Embeddings added to y should be identical with the same seed"

    # Check that the embeddings are not zero (they were actually added)
    assert not torch.allclose(
        x1_out, torch.zeros_like(x1_out)
    ), "Embeddings should change the zero tensor"

    x3 = torch.zeros((batch_size, seq_len, num_groups, emsize), device="cpu")
    y3 = torch.zeros((batch_size, seq_len, emsize), device="cpu")

    transformer.seed = 43
    x3_out, y3_out = transformer.add_embeddings(
        x3,
        y3,
        num_features=num_groups,
        seq_len=seq_len,
        cache_embeddings=False,
        use_cached_embeddings=False,
    )

    # Check that embeddings are different with different seed
    assert not torch.allclose(
        x1_out, x3_out
    ), "Embeddings should be different with different seeds"


def test_isolate_torch_rng():
    """Test that isolate_torch_rng properly isolates the random number generator state."""

    # Generate a random tensor before using isolate_torch_rng
    torch.manual_seed(123)
    tensor_before1 = torch.rand(5)
    tensor_before2 = torch.rand(5)
    torch.manual_seed(123)
    tensor_before_1 = torch.rand(5)

    # Sanity check that seeding works
    assert torch.allclose(tensor_before1, tensor_before_1)

    # Use isolate_torch_rng with a different seed
    with isolate_torch_rng(seed=123, device=torch.device("cpu")):
        # Check if seed correctly set
        isolated_tensor1 = torch.rand(5)
        isolated_tensor2 = torch.rand(5)

        # These should be identical
        assert torch.allclose(isolated_tensor1, tensor_before1)
        assert torch.allclose(isolated_tensor1, tensor_before_1)
        assert torch.allclose(isolated_tensor2, tensor_before2)

    # RNG state restorement
    tensor_after_2 = torch.rand(5)

    assert torch.allclose(tensor_before2, tensor_after_2)
    assert torch.allclose(tensor_after_2, isolated_tensor2)


def test_feature_positional_embeddings(batch_first, inputs):
    for embedding in ("normal_rand_vec", "uni_rand_vec", "learned", "subspace", None):
        model = _small_transformer(batch_first, feature_positional_embedding=embedding, seed=42)
        _assert_output_shape(model(**inputs), inputs)


def test_features_per_group(batch_first, inputs):
    model = _small_transformer(batch_first, features_per_group=inputs["x"].shape[-1])
    _assert_output_shape(model(**inputs), inputs)


@torch.inference_mode()
def test_cache_trainset_representation(batch_first, inputs):
    model = _small_transformer(batch_first, cache_trainset_representation=True)
    expected = model(**inputs)
    cached = model(x=None, y=None, test_x=inputs["test_x"])
    assert torch.allclose(expected, cached, atol=1e-7)

    model.empty_trainset_representation_cache()
    assert torch.allclose(expected, model(**inputs), atol=1e-7)


def test_decoder_dict(batch_first, inputs):
    class CustomDecoder(nn.Module):
        def __init__(self, ninp, nhid, nout):
            super().__init__()
            self.linear1 = nn.Linear(ninp, nhid)
            self.linear2 = nn.Linear(nhid, nout)

        def forward(self, x):
            return self.linear2(torch.relu(self.linear1(x)))

    decoder_dict = {
        "standard": (None, 1),  # Default MLP
        "custom": (CustomDecoder, 2),  # Custom decoder with 2 outputs
    }

    model = _small_transformer(batch_first, decoder_dict=decoder_dict)
    outputs = model(**inputs, only_return_standard_out=False)
    assert isinstance(outputs, dict)
    _assert_output_shape(outputs["standard"], inputs)
    _assert_output_shape(outputs["custom"], inputs, channels=2)


@pytest.mark.parametrize("with_y_style", [False, True], ids=["style", "style_and_y"])
def test_style_encoder(batch_first, inputs, with_y_style):
    encoder = SimpleStyleEncoder(32)
    model = _small_transformer(
        batch_first, style_encoder=encoder, y_style_encoder=encoder if with_y_style else None
    )
    # Style vectors always use batch-first layout.
    batch_size = inputs["x"].shape[0 if batch_first else 1]
    num_features = inputs["x"].shape[-1]
    if with_y_style:
        y_style = torch.randn(batch_size, 5)
        _assert_output_shape(model(**inputs, y_style=y_style), inputs)
    else:
        y_style = None

    for shape in [(batch_size, 5), (batch_size, num_features, 5)]:
        output = model(**inputs, style=torch.randn(*shape), y_style=y_style)
        _assert_output_shape(output, inputs)


@pytest.mark.parametrize(
    "multiquery_item_attention_for_test_set",
    [False, True],
)
@pytest.mark.parametrize(
    "model_batch_first_setting",
    [True, False],
    ids=["model_BF_True", "model_BF_False"],
)
@torch.inference_mode()
def test_separate_train_inference(
    multiquery_item_attention_for_test_set, model_batch_first_setting
):
    backbone = TransformerBackboneConfig().create_backbone(ninp=tabular_model.DEFAULT_EMSIZE, attention_between_features=True)
    model = tabular_model.TabularModel(
        transformer_layers=backbone,
        encoder=encoders.SequentialEncoder(
            encoders.InputNormalizationEncoderStep(
                normalize_on_train_only=True,
                normalize_x=True,
                remove_outliers=True,
            ),
            encoders.LinearInputEncoderStep(
                num_features=1,  # This encoder expects 1 feature after grouping
                emsize=tabular_model.DEFAULT_EMSIZE,
                in_keys=["main"],
                out_keys=["output"],
            ),
        ),
        batch_first=model_batch_first_setting,
    )

    for p in model.parameters():
        p += 0.01  # make it more interesting, not anymore mean 0

    model.feature_positional_embedding = None  # 'subspace'
    for layer in model.transformer_layers.layers:
        layer.multiquery_item_attention_for_test_set = (
            multiquery_item_attention_for_test_set
        )

    model.cache_trainset_representation = True
    model.reset_save_peak_mem_factor(None)
    model.empty_trainset_representation_cache()

    device = "cpu"

    n_train = 10
    n_features = 10  # Should match features_per_group for this encoder setup
    n_test = 3
    batch_size = 2
    # Create data as sequence-first initially
    x_train_sf = torch.normal(
        0.0,
        2.0,
        size=(n_train, batch_size, n_features),
        device=device,
    )
    y_sf = (x_train_sf[:, :, :1] > 1.0).float().to(device).to(torch.float)
    x_test_sf = torch.normal(
        0.0,
        1.0,
        size=(n_test, batch_size, n_features),
        device=device,
    )

    # Prepare data based on model's batch_first setting
    if model_batch_first_setting:
        x_train_model = x_train_sf.transpose(0, 1)
        y_model = y_sf.transpose(0, 1)
        x_test_model = x_test_sf.transpose(0, 1)
    else:
        x_train_model = x_train_sf
        y_model = y_sf
        x_test_model = x_test_sf

    torch.manual_seed(12345)
    # Pass only training part (x_train_model, y_model without test part)
    # The model's forward method handles combining x and test_x if test_x is provided.
    # Here, we are testing the two-step inference:
    # 1. Prime with training data (x_train_model, y_model up to n_train)
    # 2. Infer with test data (x_test_model, y=None)
    model(
        x_train_model,
        y_model[:, :n_train] if model_batch_first_setting else y_model[:n_train, :],
    )
    logits1 = model(x_test_model, None)  # y is None for inference on x_test_model

    torch.manual_seed(12345)
    # Single call with train and test data
    # model's forward will split y internally for _forward's single_eval_pos
    logits1a = model(x_train_model, y_model, x_test_model)

    assert logits1.float() == pytest.approx(
        logits1a.float(), abs=1e-5
    ), f"{logits1} != {logits1a}"


def test_input_normalization_encoder_step_skips_low_cardinality_categorical_columns():
    step = encoders.InputNormalizationEncoderStep(
        normalize_on_train_only=True,
        normalize_x=True,
        remove_outliers=True,
    )

    x = torch.tensor(
        [
            [[0.0, 1.0], [10.0, 0.0]],
            [[1.0, 3.0], [20.0, 1.0]],
            [[2.0, 5.0], [30.0, 0.0]],
            [[3.0, 7.0], [40.0, 1.0]],
        ],
        dtype=torch.float32,
    )
    categorical_inds = [[1], [1]]

    step._fit(x, single_eval_pos=3, categorical_inds=categorical_inds)
    transformed, = step._transform(x, single_eval_pos=3, categorical_inds=categorical_inds)

    assert torch.equal(transformed[:, :, 1], x[:, :, 1])
    assert not torch.equal(transformed[:, :, 0], x[:, :, 0])


def test_input_normalization_encoder_step_normalizes_only_high_cardinality_categoricals():
    step = encoders.InputNormalizationEncoderStep(
        normalize_on_train_only=True,
        normalize_x=True,
        remove_outliers=True,
    )

    x = torch.zeros((12, 2, 2), dtype=torch.float32)
    x[:, 0, 0] = torch.arange(12, dtype=torch.float32)
    x[:, 0, 1] = torch.tensor([0, 1] * 6, dtype=torch.float32)
    x[:, 1, 0] = 100.0 + torch.arange(12, dtype=torch.float32)
    x[:, 1, 1] = torch.tensor(list(range(11)) + [100.0], dtype=torch.float32)
    categorical_inds = [[1], [1]]

    step._fit(x, single_eval_pos=11, categorical_inds=categorical_inds)
    transformed, = step._transform(x, single_eval_pos=11, categorical_inds=categorical_inds)

    torch.testing.assert_close(transformed[:, 0, 1], x[:, 0, 1])

    expected_high_cardinality = encoders.normalize_data(
        x[:, 1:2, 1:2],
        normalize_positions=11,
        mean=step.mean_for_normalization[1:2, 1:2],
        std=step.std_for_normalization[1:2, 1:2],
    ).squeeze(-1).squeeze(-1)
    torch.testing.assert_close(transformed[:, 1, 1], expected_high_cardinality)


def test_input_normalization_encoder_step_reuses_categorical_mask_for_predict_only():
    step = encoders.InputNormalizationEncoderStep(
        normalize_on_train_only=True,
        normalize_x=True,
        remove_outliers=True,
    )

    x_train = torch.tensor(
        [
            [[0.0, 0.0]],
            [[1.0, 1.0]],
            [[2.0, 2.0]],
            [[3.0, 3.0]],
            [[4.0, 4.0]],
            [[5.0, 5.0]],
            [[6.0, 6.0]],
            [[7.0, 7.0]],
            [[8.0, 8.0]],
            [[9.0, 9.0]],
            [[10.0, 10.0]],
        ],
        dtype=torch.float32,
    )
    x_test = torch.tensor(
        [
            [[11.0, 11.0]],
            [[12.0, 100.0]],
        ],
        dtype=torch.float32,
    )

    step._fit(x_train, single_eval_pos=11, categorical_inds=[[1]])
    transformed, = step._transform(x_test, single_eval_pos=None, categorical_inds=[[1]])

    expected = encoders.normalize_data(
        x_test,
        mean=step.mean_for_normalization.unsqueeze(0),
        std=step.std_for_normalization.unsqueeze(0),
    )
    torch.testing.assert_close(transformed, expected)


class _RecordingInputNormalizationEncoderStep(encoders.InputNormalizationEncoderStep):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_input = None
        self.last_output = None

    def _transform(self, x: torch.Tensor, single_eval_pos: int | None, **kwargs):
        self.last_input = x.detach().clone()
        out = super()._transform(x, single_eval_pos, **kwargs)
        self.last_output = out[0].detach().clone()
        return out


@torch.inference_mode()
def test_tabular_model_passes_categorical_inds_to_input_normalization():
    recording_step = _RecordingInputNormalizationEncoderStep(
        normalize_on_train_only=True,
        normalize_x=True,
        remove_outliers=True,
    )
    backbone = TransformerBackboneConfig(
        nhead=2,
        nhid=32,
        nlayers=2,
    ).create_backbone(ninp=tabular_model.DEFAULT_EMSIZE, attention_between_features=True)
    model = tabular_model.TabularModel(
        transformer_layers=backbone,
        encoder=encoders.SequentialEncoder(
            encoders.OrdinalEncoderStep(),
            recording_step,
            encoders.LinearInputEncoderStep(
                num_features=2,
                emsize=tabular_model.DEFAULT_EMSIZE,
                in_keys=["main"],
                out_keys=["output"],
            ),
        ),
        batch_first=True,
        features_per_group=2,
    )

    x_train = torch.tensor(
        [
            [[0.0, 1.0, 10.0, 0.0], [1.0, 3.0, 11.0, 1.0], [2.0, 5.0, 12.0, 0.0]],
            [[3.0, 7.0, 13.0, 1.0], [4.0, 9.0, 14.0, 0.0], [5.0, 11.0, 15.0, 1.0]],
        ],
        dtype=torch.float32,
    )
    y_train = torch.zeros((2, 3, 1), dtype=torch.float32)
    x_test = torch.tensor(
        [
            [[6.0, 13.0, 16.0, 0.0]],
            [[7.0, 15.0, 17.0, 1.0]],
        ],
        dtype=torch.float32,
    )

    _ = model(
        x=x_train,
        y=y_train,
        test_x=x_test,
        categorical_inds=[1, 3],
    )

    assert recording_step.last_input is not None
    assert recording_step.last_output is not None
    assert torch.equal(recording_step.last_input[:, :, 1], recording_step.last_output[:, :, 1])


@pytest.mark.parametrize("attention_between_features", [False, True])
def test_transformer_overfit(attention_between_features):
    """Learn a different cyclic label permutation for each batch item."""
    with isolate_torch_rng(seed=0, device=torch.device("cpu")):
        num_classes = 3
        backbone = TransformerBackboneConfig(nhead=2, nhid=32, nlayers=2).create_backbone(
            ninp=16, attention_between_features=attention_between_features
        )
        model = TabularModel(
            transformer_layers=backbone,
            ninp=16,
            nhid=32,
            seed=42,
            decoder_dict={"standard": (None, num_classes)},
            attention_between_features=attention_between_features,
        )
        # Four test positions keep the sequence and class dimensions distinct.
        labels = torch.arange(num_classes)
        x = torch.tensor([0., 1., 2., 0.]).view(1, 4, 1).expand(3, -1, -1)
        y = (x.squeeze(-1).long() + labels[:, None]) % num_classes
        x_train, y_train = x[:, :3], y[:, :3].float().unsqueeze(-1)
        optimizer = optim.Adam(model.parameters(), lr=0.01)
        criterion = CrossEntropyLoss()

        model.train()
        for step in range(100):
            optimizer.zero_grad()
            order = torch.randperm(x_train.size(1))
            logits = model(x=x_train[:, order], y=y_train[:, order], test_x=x)
            loss = criterion(logits.transpose(1, 2), y)
            loss.backward()
            optimizer.step()

            if step % 20 == 0 and loss.item() < 0.1 and torch.equal(logits.argmax(-1), y):
                break

        assert loss.item() < 0.1
        torch.testing.assert_close(logits.argmax(-1), y)

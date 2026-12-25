import pytest
import torch
import torch.optim as optim

from pfns.model import encoders, tabular_model
from pfns.model.tabular_model import isolate_torch_rng, TabularModel
from pfns.model.backbones import TransformerBackboneConfig
from torch.nn import CrossEntropyLoss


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
    model = TabularModel(
        transformer_layers=backbone, ninp=32, nhid=64, batch_first=batch_first, **kwargs
    )
    with torch.no_grad():
        for parameter in model.parameters():  # the attention output is zero at init
            parameter.add_(0.1 * torch.randn_like(parameter))
    return model


def test_add_embeddings_normal_rand_vec():
    """The embeddings depend only on the seed and are added to a zero input."""
    model = _small_transformer(True, feature_positional_embedding="normal_rand_vec", seed=42)

    def embed(seed):
        model.seed = seed
        x, _ = model.add_embeddings(
            torch.zeros(2, 3, 4, 32),
            torch.zeros(2, 3, 32),
            num_features=4,
            seq_len=3,
            cache_embeddings=False,
            use_cached_embeddings=False,
        )
        return x

    first = embed(42)
    assert first.abs().sum() > 0
    assert torch.equal(first, embed(42))
    assert not torch.allclose(first, embed(43))


def test_isolate_torch_rng():
    """The block uses its own seed and leaves the outer random state untouched."""
    torch.manual_seed(123)
    expected = torch.rand(10)

    torch.manual_seed(123)
    before = torch.rand(5)
    with isolate_torch_rng(seed=123, device=torch.device("cpu")):
        isolated = torch.rand(10)
    after = torch.rand(5)

    assert torch.equal(isolated, expected)
    assert torch.equal(torch.cat([before, after]), expected)


@torch.inference_mode()
def test_cache_trainset_representation(batch_first, inputs):
    model = _small_transformer(batch_first, cache_trainset_representation=True)
    expected = model(**inputs)
    cached = model(x=None, y=None, test_x=inputs["test_x"])
    torch.testing.assert_close(cached, expected, rtol=0, atol=1e-5)

    model.empty_trainset_representation_cache()
    torch.testing.assert_close(model(**inputs), expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("multiquery_item_attention_for_test_set", [False, True])
@torch.inference_mode()
def test_separate_train_inference(batch_first, inputs, multiquery_item_attention_for_test_set):
    """Caching the train set first gives the same logits as one call with train and test."""
    model = _small_transformer(
        batch_first,
        encoder=encoders.SequentialEncoder(
            encoders.InputNormalizationEncoderStep(
                normalize_on_train_only=True, normalize_x=True, remove_outliers=True
            ),
            encoders.LinearInputEncoderStep(
                num_features=1, emsize=32, in_keys=["main"], out_keys=["output"]
            ),
        ),
        cache_trainset_representation=True,
    )
    for layer in model.transformer_layers.layers:
        layer.multiquery_item_attention_for_test_set = multiquery_item_attention_for_test_set

    model(inputs["x"], inputs["y"])
    separate = model(inputs["test_x"], None)
    combined = model(**inputs)

    torch.testing.assert_close(separate, combined, rtol=0, atol=1e-5)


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

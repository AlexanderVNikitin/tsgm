import numpy as np
import pytest

import tsgm
import keras


@pytest.fixture(autouse=True)
def clear_keras_session():
    keras.backend.clear_session()
    yield
    keras.backend.clear_session()


@pytest.mark.parametrize("seq_len", [1, 6, 10, 12, 13, 32])
@pytest.mark.parametrize("architecture_name", ["cvae_conv5", "t-cgan_c4"])
def test_conditional_architecture_preserves_sequence_length(architecture_name, seq_len):
    architecture = tsgm.models.architectures.zoo[architecture_name](
        seq_len=seq_len, feat_dim=2, latent_dim=2, output_dim=1
    )
    model = architecture.decoder if architecture_name == "cvae_conv5" else architecture.generator

    assert model.output_shape == (None, seq_len, 2)
    samples = model(np.zeros((2, seq_len, 3), dtype=np.float32))
    assert samples.shape == (2, seq_len, 2)


@pytest.mark.parametrize("model_kind", ["cvae", "temporal_cvae", "temporal_gan"])
def test_short_conditional_sequences_train_and_generate(model_kind):
    keras.utils.set_random_seed(17)
    seq_len = 12 if model_kind == "temporal_gan" else 10
    X = np.random.default_rng(17).uniform(0.2, 0.8, (2, seq_len, 1)).astype(np.float32)
    temporal = model_kind != "cvae"
    labels = np.ones((2, seq_len) if temporal else (2, 1), dtype=np.float32)
    architecture_name = "t-cgan_c4" if model_kind == "temporal_gan" else "cvae_conv5"
    architecture = tsgm.models.architectures.zoo[architecture_name](
        seq_len=seq_len, feat_dim=1, latent_dim=2, output_dim=1
    )
    if model_kind == "temporal_gan":
        model = tsgm.models.cgan.ConditionalGAN(
            architecture.discriminator, architecture.generator, latent_dim=2, temporal=True
        )
        model.compile(
            d_optimizer=keras.optimizers.Adam(0.005),
            g_optimizer=keras.optimizers.Adam(0.005),
            loss_fn=keras.losses.BinaryCrossentropy(),
        )
        submodels = [architecture.discriminator, architecture.generator]
    else:
        model = tsgm.models.cvae.cBetaVAE(
            architecture.encoder, architecture.decoder, latent_dim=2, temporal=temporal
        )
        model.compile(optimizer=keras.optimizers.Adam(0.005))
        submodels = [architecture.encoder, architecture.decoder]

    before = [submodel.get_weights() for submodel in submodels]
    history = model.fit(X, labels, epochs=1, batch_size=2, verbose=0)
    for initial, submodel in zip(before, submodels):
        assert any(not np.allclose(old, new) for old, new in zip(initial, submodel.get_weights()))
    assert all(np.isfinite(values[-1]) for values in history.history.values())

    samples = model.generate(labels)
    if model_kind != "temporal_gan":
        samples, generated_labels = samples
        np.testing.assert_array_equal(generated_labels, labels)
        assert model([X, labels]).shape == X.shape
    assert samples.shape == X.shape
    assert np.isfinite(keras.ops.convert_to_numpy(samples)).all()


@pytest.mark.parametrize("network_type", ["gru", "lstm"])
@pytest.mark.parametrize("n_layers", [1, 2])
def test_recurrent_network_preserves_sequence_shape(network_type, n_layers):
    model = tsgm.models.architectures.zoo["recurrent"](
        hidden_dim=3, output_dim=2, n_layers=n_layers, network_type=network_type
    ).build()

    output = model(np.ones((2, 4, 1), dtype=np.float32), training=True)

    assert output.shape == (2, 4, 2)
    assert np.isfinite(keras.ops.convert_to_numpy(output)).all()

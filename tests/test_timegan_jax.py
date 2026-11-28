"""Regression coverage for TimeGAN's five training phases on JAX."""

import numpy as np
import pytest

import tsgm
import keras


pytestmark = pytest.mark.skipif(keras.backend.backend() != "jax", reason="JAX TimeGAN regressions")


def _make_timegan(module="gru", n_layers=1):
    keras.utils.set_random_seed(42)
    model = tsgm.models.timeGAN.TimeGAN(
        seq_len=3, module=module, hidden_dim=2, n_features=1, n_layers=n_layers, batch_size=2,
    )
    model.compile()
    model._define_timegan()
    return model


@pytest.fixture
def model():
    return _make_timegan()


def _weights(network):
    return [np.asarray(variable).copy() for variable in network.trainable_variables]


@pytest.mark.parametrize("phase, updated", [
    ("autoencoder", ("embedder", "recovery")),
    ("supervisor", ("supervisor",)),
    ("generator", ("generator_aux", "supervisor")),
    ("embedder", ("embedder", "recovery")),
    ("discriminator", ("discriminator",)),
])
def test_jax_timegan_phase_updates_only_its_networks(model, phase, updated):
    networks = {
        name: getattr(model, name)
        for name in ("embedder", "recovery", "generator_aux", "supervisor", "discriminator")
    }
    before = {name: _weights(network) for name, network in networks.items()}
    samples = np.random.default_rng(9).uniform(0.2, 0.8, (2, 3, 1)).astype("float32")
    noise = next(model.get_noise_batch())
    optimizer = keras.optimizers.Adam(0.01)
    arguments = (samples, noise, optimizer) if phase in ("generator", "discriminator") else (samples, optimizer)
    losses = getattr(model, f"_train_{phase}")(*arguments)

    assert np.isfinite(np.asarray(losses)).all()
    assert int(optimizer.iterations) == 1
    slots = [np.asarray(variable) for variable in optimizer.variables[2:]]
    assert slots and any(np.any(slot) for slot in slots)
    assert all(np.isfinite(slot).all() for slot in slots)
    for name, network in networks.items():
        after = _weights(network)
        assert all(np.isfinite(value).all() for value in after)
        if name in updated:
            assert any(not np.array_equal(old, new) for old, new in zip(before[name], after)), name
        else:
            for old, new in zip(before[name], after):
                np.testing.assert_array_equal(new, old, err_msg=f"Unexpected update to {name}")


def test_jax_timegan_supervisor_matches_one_sgd_update(model):
    import jax
    import jax.numpy as jnp

    samples = jnp.asarray(np.random.default_rng(9).uniform(0.2, 0.8, (2, 3, 1)), dtype="float32")
    embedded = model.embedder(samples, training=False)
    variables = model.supervisor.trainable_variables
    before = [variable.value for variable in variables]
    state = [variable.value for variable in model.supervisor.non_trainable_variables]

    def supervised_loss(values):
        predicted, _ = model.supervisor.stateless_call(values, state, embedded, training=True)
        return jnp.mean(jnp.square(embedded[:, 1:] - predicted[:, :-1]))

    expected_loss, gradients = jax.value_and_grad(supervised_loss)(before)
    optimizer = keras.optimizers.SGD(0.1)
    actual_loss = model._train_supervisor(samples, optimizer)
    np.testing.assert_allclose(actual_loss, expected_loss, rtol=1e-5, atol=1e-7)
    for old, gradient, variable in zip(before, gradients, variables):
        np.testing.assert_allclose(variable, old - 0.1 * gradient, rtol=1e-5, atol=1e-7)
    assert int(optimizer.iterations) == 1


@pytest.mark.parametrize("module,n_layers", [("gru", 1), ("lstm", 2)])
def test_jax_timegan_fit_repeats_partial_batches_and_keeps_state(module, n_layers):
    model = _make_timegan(module, n_layers)
    samples = np.random.default_rng(7).uniform(0.2, 0.8, (3, 3, 1)).astype("float32")
    batches = model._get_data_batch(samples, len(samples))
    for _ in range(2):
        full, partial = next(batches), next(batches)
        assert full.shape == (2, 3, 1) and partial.shape == (1, 3, 1)
        actual = np.concatenate([full, partial])
        np.testing.assert_array_equal(np.sort(actual[:, 0, 0]), np.sort(samples[:, 0, 0]))

    seed_before = np.asarray(model.seed_generator.state).copy()
    first_noise = next(model.get_noise_batch())
    second_noise = next(model.get_noise_batch())
    assert not np.array_equal(first_noise, second_noise)
    assert int(model.seed_generator.state[1]) == int(seed_before[1]) + 2

    model.fit(samples, epochs=2, checkpoints_interval=1, generate_synthetic=(0,))
    assert model.synthetic_data_generated_in_training[0].shape == samples.shape
    assert all(len(values) == 2 and np.isfinite(values).all() for values in model.training_losses_history.values())
    optimizers = (model.autoencoder_opt, model.adversarialsup_opt, model.generator_opt,
                  model.embedder_opt, model.discriminator_opt)
    assert [int(optimizer.iterations) for optimizer in optimizers] == [2, 2, 4, 4, 2]
    before = _weights(model.generator_aux)
    seed_before = np.asarray(model.seed_generator.state).copy()
    model.fit(samples, epochs=1)
    assert [int(optimizer.iterations) for optimizer in optimizers] == [3, 3, 6, 6, 3]
    assert all(len(values) == 3 and np.isfinite(values).all() for values in model.training_losses_history.values())
    assert any(not np.array_equal(old, new) for old, new in zip(before, _weights(model.generator_aux)))
    assert int(model.seed_generator.state[1]) > int(seed_before[1])
    generated = model.generate(5)
    next_generated = model.generate(5)
    assert generated.shape == next_generated.shape == (5, 3, 1)
    assert np.isfinite(generated).all() and np.isfinite(next_generated).all()
    assert not np.array_equal(generated, next_generated)
    assert model.generate(0).shape == (0, 3, 1)

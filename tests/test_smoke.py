from endoverse.config import ExperimentConfig
from endoverse.models import SharedLatentWorldModel

def test_import_and_model_init():
    cfg = ExperimentConfig(image_size=16, context_slices=3, hidden_channels=4, latent_dim=8, transformer_depth=1, num_heads=1)
    model = SharedLatentWorldModel(in_channels=3, hidden_channels=4, latent_dim=8, depth=1, num_heads=1)
    assert cfg.context_slices == 3
    assert model is not None

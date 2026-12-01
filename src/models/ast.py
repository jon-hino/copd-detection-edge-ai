from transformers import ASTConfig, ASTForAudioClassification


def get_ast(num_classes=2):

    config = ASTConfig(
        num_labels=num_classes,
        num_mel_bins=128,
        max_length=157
    )

    model = ASTForAudioClassification(config)

    return model

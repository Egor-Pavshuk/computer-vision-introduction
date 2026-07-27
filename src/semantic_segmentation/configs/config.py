BATCH_SIZE = 8
LEARNING_RATE = 1e-3
EPOCHS = 10
LOSS = "CrossEntropyLoss"

MODEL_NAME = "semantic_segmentation"

BEST_MODEL_PATH = "src/semantic_segmentation/results/weights"
CHECKPOINT_NAME = "model_state_dict"

MASK_DATA_PATH = "src/semantic_segmentation/dataset/.data/annotations/trimaps"
IMAGES_DATA_PATH = "src/semantic_segmentation/dataset/.data/images"
TRAINVAL_SPLIT_PATH = "src/semantic_segmentation/dataset/.data/annotations/trainval.txt"
TEST_SPLIT_PATH = "src/semantic_segmentation/dataset/.data/annotations/test.txt"

RESULTS_PATH = "src/semantic_segmentation/results"

# WANDB
WANDB_RUN_NAME = "unet-cross-entropy"
WANDB_ARCHITECTURE = "U-Net"
WANDB_IMAGE_SIZE = 256
WANDB_OPTIMIZER = "Adam"
WANDB_DATASET = "Oxford-IIIT Pet"
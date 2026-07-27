import argparse
import torch
import time
from .engine import Trainer, Tester, Predictor, ModelMode, WandbTracker
from .configs import *
from .dataset import DataLoader
from .models import ModelFactory
from .utils import plot_loss, plot_accuracy, save_results

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        action="store_true",
        help="Train segmentation model"
    )

    parser.add_argument(
        "--predict",
        type=str,
        help="Run inference"
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if args.train:
        train_model(device)

    elif args.predict:
        predict(device, args.predict)

def train_model(device):

    train_loader, val_loader, test_loader = DataLoader(BATCH_SIZE).create_data_loaders()

    model = ModelFactory(
        mode = ModelMode.TRAIN,
        device = device,
        loss=LOSS
    ).get_model()

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    tracker = initialize_tracker()

    start_time = time.time()

    trainer = Trainer(model, train_loader, val_loader, criterion, optimizer, tracker, device, num_epochs=EPOCHS)

    history = trainer.train()

    training_time = time.time() - start_time

    checkpoint = torch.load(f"{BEST_MODEL_PATH}/{LOSS}_checkpoint.pth", map_location=device)
    model.load_state_dict(checkpoint[CHECKPOINT_NAME])
    model.eval()

    tester = Tester(model, test_loader, criterion, device)
    test_loss, test_acc = tester.test()

    plot_loss(
        history["train_losses"],
        history["val_losses"],
        MODEL_NAME + "_" + LOSS
        )
    
    plot_accuracy(
        history["train_accuracies"],
        history["val_accuracies"],
        MODEL_NAME + "_" + LOSS
    )
    
    save_results(
        MODEL_NAME + "_" + LOSS,
        test_acc,
        test_loss,
        EPOCHS,
        BATCH_SIZE,
        LEARNING_RATE,
        training_time,
        "Adam"
    )

def initialize_tracker():
    return WandbTracker(
        project_name=MODEL_NAME,
        run_name=WANDB_RUN_NAME,
        config={
            "architecture": WANDB_ARCHITECTURE,
            "dataset": WANDB_DATASET,
            "loss": LOSS,
            "image_size": WANDB_IMAGE_SIZE,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "optimizer": WANDB_OPTIMIZER,
            "learning_rate": LEARNING_RATE
        })

def predict(device, loss):
    model = ModelFactory(
                mode = ModelMode.INFERENCE,
                device = device,
                loss=loss
            ).get_model()

    

if __name__ == "__main__":
    main()
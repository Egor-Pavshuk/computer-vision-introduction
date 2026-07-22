import argparse
import torch
import time
from .engine import train, Predictor
from .configs import *
from .dataset import create_data_loaders
from .models import ModelFactory

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        action="store_true",
        help="Train segmentation model"
    )

    parser.add_argument(
        "--predict",
        action="store_true",
        help="Run inference"
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if args.train:
        train_model(device)

    elif args.predict:
        model = Predictor(BEST_MODEL_PATH)
        #process_directory(model)

def train_model(device):

    train_loader, val_loader, test_loader = create_data_loaders(BATCH_SIZE)

    model = ModelFactory(
        mode = "train",
        device = device
    ).get_model()

    x = torch.randn(2, 1, 256, 256, device=device)

    output = model(x)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    start_time = time.time()

    #history = train.train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=EPOCHS)

    training_time = time.time() - start_time

    # checkpoint = torch.load(f"results/models/{MODEL_NAME}_model.pth", map_location=device)
    # model.load_state_dict(checkpoint["model_state_dict"])
    # model.eval()

    #test_loss, test_acc = test.test_model(model, test_loader, criterion, device)

    train()

if __name__ == "__main__":
    main()
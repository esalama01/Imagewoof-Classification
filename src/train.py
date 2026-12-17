
import os 
import torch 
import data_setup, engine, model_builder, utils
from torchvision import transforms
from datasets import load_dataset

NUM_EPOCHS = 20
BATCH_SIZE = 64
HIDDEN_UNITS = 32
LEARNING_RATE = 0.01

subset = "full_size"
dataset = load_dataset(
    "parquet",
    data_files={
        "train": f"hf://datasets/frgfm/imagewoof@refs/convert/parquet/{subset}/train/*.parquet",
        "validation": f"hf://datasets/frgfm/imagewoof@refs/convert/parquet/{subset}/validation/*.parquet",
    },
)
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

data_transform = transforms.Compose([
	transforms.Resize((64,64)),
	transforms.ToTensor()
])
train_dataloader, test_dataloader, class_names = data_setup.create_dataloader(
    train_data = dataset['train'],
    testing_data= dataset['validation'],
    transform = data_transform,
    batch_size = BATCH_SIZE
)
model = model_builder.DogsClassifier(
    input_shape = 3,
    hidden_units = HIDDEN_UNITS,
    output_shape = len(class_names)
).to(device)

loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = LEARNING_RATE)

engine.train(
    model  = model,
    train_dataloader = train_dataloader,
    test_dataloader = test_dataloader,
    loss_fn = loss_fn,
    optimizer = optimizer,
    epochs = NUM_EPOCHS,
    device = device
)
utils.save_model(model=model, target_dir="models", model_name="dogs_classification_model.pth")

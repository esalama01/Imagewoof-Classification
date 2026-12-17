import os
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from datasets import load_dataset

"""
subset = "full_size"
dataset = load_dataset(
    "parquet",
    data_files={
        "train": f"hf://datasets/frgfm/imagewoof@refs/convert/parquet/{subset}/train/*.parquet",
        "validation": f"hf://datasets/frgfm/imagewoof@refs/convert/parquet/{subset}/validation/*.parquet",
    },
)
"""
class_names = dataset["train"].features["label"].names
train_dataset = dataset['train']
validation_data = dataset['validation']

class	dogsdataset(Dataset):
	def __init__(self, dataset, transform = None):
		super().__init__()
		self.train_data = dataset['train']
		self.transform = transform
		self.classes = dataset['train'].features["label"].names
		self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
	def load_image(self, index):
		return self.train_data[index]
	def display_image(self, index):
		img = self.load_image(index)['image']
		plt.imshow(img)
	def	__len__(self):
		return len(self.train_data)
	def __get_item(self, index):
		sample = self.load_image(index)
		class_name = self.classes[sample['label']]
		class_idx = self.class_to_idx[class_name]
		if (self.transform):
			return self.transform(sample['image']), class_idx
		return sample['image'], class_idx

def create_dataloader(transform, batch_size, training_data = train_dataset, testing_data = None , num_workers = 1):
	train_data = dogsdataset(dataset = train_data, transform =  transform)
	if (testing_data):
		test_data = dogsdataset(dataset = testing_data, transform = transform)
	else:
		test_data = None
	class_names = train_data.classes
	train_dataloader = DataLoader(
		train_data,
		batch_size = batch_size,
		shuffle = True,
		num_workers = num_workers,
		pin_memory = True
	)
	if (test_data):
		test_dataloader = DataLoader(
			test_data,
			batch_size = batch_size,
			shuffle = False,
			num_workers = num_workers,
			pin_memory = True
		)
	else:
		test_dataloader = None
	return train_dataloader, test_dataloader, class_names

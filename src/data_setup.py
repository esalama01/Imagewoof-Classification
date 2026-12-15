import os
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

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

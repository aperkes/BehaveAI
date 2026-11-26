#!/usr/bin/env python3
"""Minimal track-supervised contrastive identity learning for BehaveAI.

Tracks provide weak supervision: crops from one track are positive pairs and
tracks present in the same frame are negative pairs.  The learned track
embeddings are clustered into the requested number of individual identities.
An optional parent checkpoint initializes the child model before fine-tuning.
"""

import argparse
import csv
import os
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

try:
	import torch
	import torch.nn as nn
	import torch.nn.functional as F
except ImportError as exc:
	torch = None
	nn = None
	F = None
	TORCH_IMPORT_ERROR = exc
else:
	TORCH_IMPORT_ERROR = None


INPUT_SIZE = 96
EMBEDDING_DIM = 64


class IdentityEncoder(nn.Module if nn is not None else object):
	"""Small convolutional encoder suitable for cropped animal images."""

	def __init__(self, embedding_dim=EMBEDDING_DIM):
		super().__init__()
		self.features = nn.Sequential(
			nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ReLU(inplace=True),
			nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),
			nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(inplace=True),
			nn.AdaptiveAvgPool2d(1),
		)
		self.embedding = nn.Linear(128, embedding_dim)

	def forward(self, images):
		features = self.features(images).flatten(1)
		return F.normalize(self.embedding(features), dim=1)


def _require_torch():
	if torch is None:
		raise RuntimeError(
			"Contrastive learning requires PyTorch. Original import error: "
			f"{TORCH_IMPORT_ERROR}"
		)


def _device(requested):
	if requested != 'auto':
		return torch.device(requested)
	if torch.cuda.is_available():
		return torch.device('cuda')
	if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
		return torch.device('mps')
	return torch.device('cpu')


def _read_manifest(path):
	with open(path, newline='', encoding='utf-8') as handle:
		reader = csv.DictReader(handle)
		required = {'source_video', 'frame', 'track_id', 'x1', 'y1', 'x2', 'y2'}
		missing = required.difference(reader.fieldnames or [])
		if missing:
			raise ValueError(f"Crop manifest is missing: {', '.join(sorted(missing))}")
		rows = [dict(row) for row in reader]
	if not rows:
		raise ValueError('Crop manifest contains no detections.')
	return rows


def _track_metadata(rows):
	indices_by_track = defaultdict(list)
	tracks_by_frame = defaultdict(set)
	for index, row in enumerate(rows):
		track = str(row['track_id'])
		indices_by_track[track].append(index)
		tracks_by_frame[(os.path.abspath(row['source_video']), int(row['frame']))].add(track)

	negative_pairs = set()
	for tracks in tracks_by_frame.values():
		tracks = sorted(tracks)
		for first_index, first in enumerate(tracks):
			for second in tracks[first_index + 1:]:
				negative_pairs.add((first, second))
	return indices_by_track, sorted(negative_pairs)


def _sample_indices(indices_by_track, max_crops_per_track, rng):
	selected = []
	for indices in indices_by_track.values():
		if len(indices) > max_crops_per_track:
			selected.extend(rng.sample(indices, max_crops_per_track))
		else:
			selected.extend(indices)
	return sorted(selected)


def _letterbox(image, size=INPUT_SIZE):
	height, width = image.shape[:2]
	if height < 1 or width < 1:
		raise ValueError('Cannot resize an empty identity crop.')
	scale = min(size / width, size / height)
	new_width = max(1, int(round(width * scale)))
	new_height = max(1, int(round(height * scale)))
	resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
	canvas = np.zeros((size, size, 3), dtype=np.uint8)
	x_offset = (size - new_width) // 2
	y_offset = (size - new_height) // 2
	canvas[y_offset:y_offset + new_height, x_offset:x_offset + new_width] = resized
	return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def _load_crops(rows, selected_indices):
	"""Decode selected crops in frame order and return normalized tensors."""
	selected = set(selected_indices)
	by_video = defaultdict(lambda: defaultdict(list))
	for index in selected_indices:
		row = rows[index]
		by_video[os.path.abspath(row['source_video'])][int(row['frame'])].append(index)

	crops = {}
	for video, indices_by_frame in by_video.items():
		capture = cv2.VideoCapture(video)
		if not capture.isOpened():
			raise RuntimeError(f'Could not open source video: {video}')
		for frame_number in sorted(indices_by_frame):
			capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number - 1)
			ok, frame = capture.read()
			if not ok:
				capture.release()
				raise RuntimeError(f'Could not read frame {frame_number} from {video}')
			height, width = frame.shape[:2]
			for index in indices_by_frame[frame_number]:
				row = rows[index]
				x1, y1, x2, y2 = (int(float(row[name])) for name in ('x1', 'y1', 'x2', 'y2'))
				x1, x2 = max(0, x1), min(width, x2)
				y1, y2 = max(0, y1), min(height, y2)
				if x2 <= x1 or y2 <= y1:
					raise ValueError(f'Invalid crop at manifest row {index + 2}.')
				array = _letterbox(frame[y1:y2, x1:x2])
				crops[index] = torch.from_numpy(array.transpose(2, 0, 1).copy()).float().div_(255)
		capture.release()
	if set(crops) != selected:
		raise RuntimeError('Not all selected identity crops could be decoded.')
	return crops


def _augment(batch):
	"""Apply inexpensive crop augmentation without adding dependencies."""
	if batch.shape[0] == 0:
		return batch
	flip_mask = torch.rand(batch.shape[0], device=batch.device) < 0.5
	batch = batch.clone()
	batch[flip_mask] = torch.flip(batch[flip_mask], dims=(3,))
	brightness = 0.85 + 0.3 * torch.rand(batch.shape[0], 1, 1, 1, device=batch.device)
	return (batch * brightness).clamp_(0, 1)


def _train(model, crops, indices_by_track, negative_pairs, device, epochs, batch_size, rng):
	positive_tracks = [track for track, indices in indices_by_track.items()
					   if sum(index in crops for index in indices) >= 2]
	usable_negative_pairs = [pair for pair in negative_pairs
						 if any(i in crops for i in indices_by_track[pair[0]])
						 and any(i in crops for i in indices_by_track[pair[1]])]
	if not positive_tracks:
		raise ValueError('Contrastive learning needs at least one track with two detections.')
	if not usable_negative_pairs:
		raise ValueError('Contrastive learning needs at least two tracks visible in the same frame.')

	available = {track: [index for index in indices if index in crops]
				 for track, indices in indices_by_track.items()}
	optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
	steps = max(10, min(200, len(crops) // max(1, batch_size)))
	model.train()
	for epoch in range(epochs):
		running_loss = 0.0
		for _ in range(steps):
			first, second, targets = [], [], []
			positive_count = batch_size // 2
			for _ in range(positive_count):
				track = rng.choice(positive_tracks)
				a, b = rng.sample(available[track], 2)
				first.append(crops[a]); second.append(crops[b]); targets.append(1.0)
			for _ in range(batch_size - positive_count):
				track_a, track_b = rng.choice(usable_negative_pairs)
				first.append(crops[rng.choice(available[track_a])])
				second.append(crops[rng.choice(available[track_b])])
				targets.append(0.0)

			first = _augment(torch.stack(first).to(device))
			second = _augment(torch.stack(second).to(device))
			targets = torch.tensor(targets, device=device)
			distances = torch.linalg.vector_norm(model(first) - model(second), dim=1)
			loss = (targets * distances.square()
					+ (1 - targets) * torch.relu(1.0 - distances).square()).mean()
			optimizer.zero_grad(set_to_none=True)
			loss.backward()
			optimizer.step()
			running_loss += float(loss.detach())
		print(f'Contrastive epoch {epoch + 1}/{epochs}: loss {running_loss / steps:.4f}', flush=True)


def _track_embeddings(model, crops, indices_by_track, device, batch_size):
	model.eval()
	result = {}
	with torch.no_grad():
		for track, indices in indices_by_track.items():
			indices = [index for index in indices if index in crops]
			vectors = []
			for start in range(0, len(indices), batch_size):
				batch = torch.stack([crops[index] for index in indices[start:start + batch_size]]).to(device)
				vectors.append(model(batch).cpu().numpy())
			mean = np.concatenate(vectors).mean(axis=0)
			result[track] = mean / max(np.linalg.norm(mean), 1e-12)
	return result


def _kmeans(vectors, clusters, rng, iterations=100):
	if len(vectors) < clusters:
		raise ValueError(
			f'Found only {len(vectors)} usable tracks for {clusters} requested individuals.'
		)
	centers = [vectors[rng.randrange(len(vectors))]]
	while len(centers) < clusters:
		distances = np.min(
			np.stack([np.sum((vectors - center) ** 2, axis=1) for center in centers]), axis=0
		)
		if float(distances.sum()) <= 0:
			centers.append(vectors[rng.randrange(len(vectors))])
		else:
			centers.append(vectors[rng.choices(range(len(vectors)), weights=distances, k=1)[0]])
	centers = np.stack(centers)
	assignments = np.full(len(vectors), -1, dtype=np.int64)
	for _ in range(iterations):
		new_assignments = np.argmin(
			np.sum((vectors[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1
		)
		if np.array_equal(assignments, new_assignments):
			break
		assignments = new_assignments
		for cluster in range(clusters):
			members = vectors[assignments == cluster]
			if len(members):
				centers[cluster] = members.mean(axis=0)
	return assignments


def _write_predictions(path, rows, identity_by_track):
	fieldnames = list(rows[0])
	for name in ('original_id', 'predicted_identity'):
		if name not in fieldnames:
			fieldnames.append(name)
	if 'id' not in fieldnames:
		fieldnames.append('id')
	with open(path, 'w', newline='', encoding='utf-8') as handle:
		writer = csv.DictWriter(handle, fieldnames=fieldnames)
		writer.writeheader()
		for row in rows:
			output = dict(row)
			output['original_id'] = row['track_id']
			identity = identity_by_track[str(row['track_id'])]
			output['predicted_identity'] = identity
			output['id'] = identity
			writer.writerow(output)


def run_contrastive(manifest, output_dir, num_individuals, parent_checkpoint='',
					epochs=20, device='auto', seed=42, max_crops_per_track=100,
					batch_size=64):
	"""Train, assign identities, and return the prediction CSV path."""
	_require_torch()
	if num_individuals < 2:
		raise ValueError('num_individuals must be at least 2.')
	if epochs < 1:
		raise ValueError('epochs must be at least 1.')
	rng = random.Random(seed)
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)

	output_dir = Path(output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	rows = _read_manifest(manifest)
	indices_by_track, negative_pairs = _track_metadata(rows)
	selected = _sample_indices(indices_by_track, max_crops_per_track, rng)
	crops = _load_crops(rows, selected)
	run_device = _device(device)
	model = IdentityEncoder().to(run_device)
	if parent_checkpoint:
		checkpoint = torch.load(parent_checkpoint, map_location=run_device)
		state = checkpoint.get('model_state', checkpoint)
		model.load_state_dict(state)
		print(f'Initialized contrastive model from parent: {parent_checkpoint}', flush=True)

	_train(model, crops, indices_by_track, negative_pairs, run_device, epochs, batch_size, rng)
	checkpoint_path = output_dir / 'contrastive_identity.pt'
	torch.save({
		'model_state': model.state_dict(),
		'input_size': INPUT_SIZE,
		'embedding_dim': EMBEDDING_DIM,
		'num_individuals': num_individuals,
	}, checkpoint_path)

	embeddings = _track_embeddings(model, crops, indices_by_track, run_device, batch_size)
	tracks = sorted(embeddings)
	assignments = _kmeans(np.stack([embeddings[track] for track in tracks]), num_individuals, rng)
	identity_by_track = {track: int(identity) for track, identity in zip(tracks, assignments)}
	predictions_path = output_dir / 'identity_predictions.csv'
	_write_predictions(predictions_path, rows, identity_by_track)
	print(f'Saved contrastive model: {checkpoint_path}', flush=True)
	print(f'Saved identity predictions: {predictions_path}', flush=True)
	return predictions_path


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument('--manifest', required=True)
	parser.add_argument('--output-dir', required=True)
	parser.add_argument('--num-individuals', required=True, type=int)
	parser.add_argument('--parent-checkpoint', default='')
	parser.add_argument('--epochs', type=int, default=20)
	parser.add_argument('--device', default='auto')
	args = parser.parse_args()
	run_contrastive(
		args.manifest, args.output_dir, args.num_individuals,
		args.parent_checkpoint, args.epochs, args.device,
	)


if __name__ == '__main__':
	main()

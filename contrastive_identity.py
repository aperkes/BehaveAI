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
DEFAULT_MAX_CROPS = 25_000
FORWARD_DECODE_LIMIT = 250


class IdentityEncoder(nn.Module if nn is not None else object):
	"""Small convolutional encoder suitable for cropped animal images."""

	def __init__(self, embedding_dim=EMBEDDING_DIM, input_channels=1):
		super().__init__()
		self.input_channels = input_channels
		self.features = nn.Sequential(
			nn.Conv2d(input_channels, 32, 5, stride=2, padding=2), nn.ReLU(inplace=True),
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


def _sample_indices(indices_by_track, max_crops_per_track, max_crops):
	"""Select time-spaced crops while preserving coverage of every track."""
	tracks = list(indices_by_track)
	lengths = np.asarray([
		min(len(indices_by_track[track]), max_crops_per_track) for track in tracks
	], dtype=np.int64)
	total_available = int(lengths.sum())
	if max_crops <= 0 or total_available <= max_crops:
		quotas = lengths
	else:
		minimums = np.minimum(lengths, 2)
		minimum_required = int(minimums.sum())
		if max_crops < minimum_required:
			raise ValueError(
				f'Global crop cap {max_crops:,} is too small to retain one crop per '
				f'track and two where available; at least {minimum_required:,} are required.'
			)
		quotas = minimums.copy()
		capacities = lengths - quotas
		remaining = max_crops - minimum_required
		while remaining > 0 and int(capacities.sum()) > 0:
			shares = remaining * capacities / capacities.sum()
			additions = np.minimum(capacities, np.floor(shares).astype(np.int64))
			if not additions.any():
				order = np.argsort(-shares)
				additions[order[:min(remaining, len(order))]] = 1
				additions = np.minimum(additions, capacities)
			quotas += additions
			capacities -= additions
			remaining -= int(additions.sum())

	selected = []
	for track, quota in zip(tracks, quotas):
		indices = indices_by_track[track]
		positions = np.linspace(0, len(indices) - 1, int(quota), dtype=np.int64)
		selected.extend(indices[int(position)] for position in np.unique(positions))
	print(
		f'Representative crop selection: {len(selected):,}/{total_available:,} crops '
		f'from {len(tracks):,} tracks '
		f'(global cap: {"unlimited" if max_crops <= 0 else f"{max_crops:,}"}).',
		flush=True,
	)
	return sorted(selected)


def _letterbox(image, size=INPUT_SIZE, input_channels=1):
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
	if input_channels == 1:
		return cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)[:, :, None]
	return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def _load_crops(rows, selected_indices, input_channels):
	"""Decode selected crops with forward reads and retain compact uint8 tensors."""
	selected = set(selected_indices)
	by_video = defaultdict(lambda: defaultdict(list))
	for index in selected_indices:
		row = rows[index]
		by_video[os.path.abspath(row['source_video'])][int(row['frame'])].append(index)

	total_frames = sum(len(indices_by_frame) for indices_by_frame in by_video.values())
	completed_frames = 0
	progress_interval = max(1, total_frames // 10)
	crops = {}
	for video, indices_by_frame in by_video.items():
		print(
			f'  Decoding {len(indices_by_frame)} sampled frames from {os.path.basename(video)}',
			flush=True,
		)
		capture = cv2.VideoCapture(video)
		if not capture.isOpened():
			raise RuntimeError(f'Could not open source video: {video}')
		last_frame_number = None
		seek_count = 0
		forward_count = 0
		for frame_number in sorted(indices_by_frame):
			gap = None if last_frame_number is None else frame_number - last_frame_number
			if gap is None or gap > FORWARD_DECODE_LIMIT:
				capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number - 1)
				seek_count += 1
			else:
				for _ in range(gap - 1):
					if not capture.grab():
						capture.release()
						raise RuntimeError(
							f'Could not advance to frame {frame_number} in {video}'
						)
					forward_count += gap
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
				array = _letterbox(
					frame[y1:y2, x1:x2], input_channels=input_channels)
				crops[index] = torch.from_numpy(array.transpose(2, 0, 1).copy())
			last_frame_number = frame_number
			completed_frames += 1
			if completed_frames % progress_interval == 0 or completed_frames == total_frames:
				print(
					f'  {completed_frames}/{total_frames} sampled frames decoded '
					f'({100 * completed_frames / total_frames:.0f}%)',
					flush=True,
				)
		capture.release()
		print(
			f'  Decode strategy: {seek_count} seeks, {forward_count} frames advanced '
			f'sequentially',
			flush=True,
		)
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


def _crop_batch(crops, indices, device):
	return torch.stack([crops[index] for index in indices]).to(
		device=device, dtype=torch.float32).div_(255)


def _load_parent_state(model, checkpoint, input_channels):
	"""Load a parent encoder, adapting its first layer between gray and RGB."""
	state = checkpoint.get('model_state', checkpoint)
	state = dict(state)
	weight_name = 'features.0.weight'
	if weight_name in state:
		parent_channels = state[weight_name].shape[1]
		if parent_channels == 3 and input_channels == 1:
			state[weight_name] = state[weight_name].sum(dim=1, keepdim=True)
			print('Adapted RGB parent input weights for grayscale training.', flush=True)
		elif parent_channels == 1 and input_channels == 3:
			state[weight_name] = state[weight_name].repeat(1, 3, 1, 1).div(3)
			print('Adapted grayscale parent input weights for RGB training.', flush=True)
	model.load_state_dict(state)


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
	print(
		f'Training contrastive encoder: {epochs} epochs, {steps} batches/epoch, '
		f'batch size {batch_size}',
		flush=True,
	)
	model.train()
	for epoch in range(epochs):
		running_loss = 0.0
		for step in range(steps):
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

			first = _augment(torch.stack(first).to(
				device=device, dtype=torch.float32).div_(255))
			second = _augment(torch.stack(second).to(
				device=device, dtype=torch.float32).div_(255))
			targets = torch.tensor(targets, device=device)
			distances = torch.linalg.vector_norm(model(first) - model(second), dim=1)
			loss = (targets * distances.square()
					+ (1 - targets) * torch.relu(1.0 - distances).square()).mean()
			optimizer.zero_grad(set_to_none=True)
			loss.backward()
			optimizer.step()
			running_loss += float(loss.detach())
			if (step + 1) % max(1, steps // 5) == 0 or step + 1 == steps:
				print(
					f'  epoch {epoch + 1}/{epochs}, batch {step + 1}/{steps}: '
					f'loss {running_loss / (step + 1):.4f}',
					flush=True,
				)
		print(f'Contrastive epoch {epoch + 1}/{epochs}: loss {running_loss / steps:.4f}', flush=True)


def _track_embeddings(model, crops, indices_by_track, device, batch_size):
	model.eval()
	result = {}
	total_tracks = len(indices_by_track)
	with torch.no_grad():
		for track_number, (track, indices) in enumerate(indices_by_track.items(), start=1):
			indices = [index for index in indices if index in crops]
			vectors = []
			for start in range(0, len(indices), batch_size):
				batch = _crop_batch(crops, indices[start:start + batch_size], device)
				vectors.append(model(batch).cpu().numpy())
			mean = np.concatenate(vectors).mean(axis=0)
			result[track] = mean / max(np.linalg.norm(mean), 1e-12)
			if track_number % max(1, total_tracks // 10) == 0 or track_number == total_tracks:
				print(
					f'  {track_number}/{total_tracks} track embeddings computed '
					f'({100 * track_number / total_tracks:.0f}%)',
					flush=True,
				)
	return result


def _initial_centers(vectors, clusters, rng):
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
	return np.stack(centers)


def _squared_distances(vectors, centers):
	return np.sum((vectors[:, None, :] - centers[None, :, :]) ** 2, axis=2)


def _kmeans(vectors, clusters, rng, iterations=100):
	centers = _initial_centers(vectors, clusters, rng)
	assignments = np.full(len(vectors), -1, dtype=np.int64)
	for _ in range(iterations):
		new_assignments = np.argmin(_squared_distances(vectors, centers), axis=1)
		if np.array_equal(assignments, new_assignments):
			break
		assignments = new_assignments
		for cluster in range(clusters):
			members = vectors[assignments == cluster]
			if len(members):
				centers[cluster] = members.mean(axis=0)
	return assignments


def _constrained_assignment(distances, conflicts):
	"""Greedily assign the most certain tracks while respecting co-occurrence."""
	assignments = np.full(len(distances), -1, dtype=np.int64)
	ordered_distances = np.sort(distances, axis=1)
	if distances.shape[1] > 1:
		certainty = ordered_distances[:, 1] - ordered_distances[:, 0]
	else:
		certainty = -ordered_distances[:, 0]
	order = sorted(
		range(len(distances)),
		key=lambda index: (-certainty[index], ordered_distances[index, 0], index),
	)
	for index in order:
		unavailable = {
			int(assignments[neighbor])
			for neighbor in conflicts[index]
			if assignments[neighbor] >= 0
		}
		for identity in np.argsort(distances[index]):
			if int(identity) not in unavailable:
				assignments[index] = int(identity)
				break
	return assignments


def _constrained_kmeans(vectors, clusters, conflicts, rng, iterations=100):
	"""K-means whose assignment step prevents identities from co-occurring."""
	centers = _initial_centers(vectors, clusters, rng)
	assignments = np.full(len(vectors), -2, dtype=np.int64)
	for _ in range(iterations):
		new_assignments = _constrained_assignment(
			_squared_distances(vectors, centers), conflicts)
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


def add_identities_to_overlay(overlay_path, predictions_path, scale_factor=1.0,
							  font_size=0.5, line_thickness=1):
	"""Add contrastive identity badges to an existing detected overlay video."""
	identities_by_frame = defaultdict(list)
	with open(predictions_path, newline='', encoding='utf-8') as handle:
		reader = csv.DictReader(handle)
		if 'overlay_frame' not in (reader.fieldnames or []):
			raise ValueError(
				'Identity predictions lack overlay_frame values required for video rendering.'
			)
		for row in reader:
			identities_by_frame[int(row['overlay_frame'])].append(row)

	overlay_path = Path(overlay_path)
	temporary_path = overlay_path.with_name(overlay_path.stem + '_identity_tmp.mp4')
	capture = cv2.VideoCapture(str(overlay_path))
	if not capture.isOpened():
		raise RuntimeError(f'Could not open overlay video for identity rendering: {overlay_path}')
	fps = capture.get(cv2.CAP_PROP_FPS)
	width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
	height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
	total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
	writer = cv2.VideoWriter(
		str(temporary_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
	if not writer.isOpened():
		capture.release()
		raise RuntimeError(f'Could not create identity overlay video: {temporary_path}')

	print(f'Adding contrastive identities to overlay video: {overlay_path}', flush=True)
	frame_number = 0
	progress_interval = max(1, total_frames // 10)
	try:
		while True:
			ok, frame = capture.read()
			if not ok:
				break
			frame_number += 1
			for row in identities_by_frame.get(frame_number, []):
				identity = int(row['predicted_identity'])
				x1 = int(round(float(row['x1']) * scale_factor))
				y2 = int(round(float(row['y2']) * scale_factor))
				label = f'Identity {identity}' if identity >= 0 else 'Identity unassigned'
				color = ((37 * (identity + 3)) % 206 + 50,
						 (83 * (identity + 5)) % 206 + 50,
						 (149 * (identity + 7)) % 206 + 50) if identity >= 0 else (160, 160, 160)
				(text_width, text_height), baseline = cv2.getTextSize(
					label, cv2.FONT_HERSHEY_SIMPLEX, font_size, line_thickness)
				label_x = min(max(0, x1), max(0, width - text_width - 6))
				label_y = min(height - baseline - 3, max(text_height + 5, y2 + text_height + 5))
				cv2.rectangle(
					frame,
					(label_x, label_y - text_height - 5),
					(label_x + text_width + 6, label_y + baseline + 2),
					(0, 0, 0), -1,
				)
				cv2.putText(
					frame, label, (label_x + 3, label_y - 2),
					cv2.FONT_HERSHEY_SIMPLEX, font_size, color,
					line_thickness, cv2.LINE_AA,
				)
			writer.write(frame)
			if frame_number % progress_interval == 0 or frame_number == total_frames:
				print(
					f'  {frame_number}/{total_frames} overlay frames rendered '
					f'({100 * frame_number / max(1, total_frames):.0f}%)',
					flush=True,
				)
	finally:
		capture.release()
		writer.release()

	if frame_number == 0:
		if temporary_path.exists():
			temporary_path.unlink()
		raise RuntimeError(f'Overlay video contained no readable frames: {overlay_path}')
	os.replace(temporary_path, overlay_path)
	print(f'Saved identity overlay video: {overlay_path}', flush=True)
	return overlay_path


def run_contrastive(manifest, output_dir, num_individuals, parent_checkpoint='',
					epochs=20, device='auto', seed=42, max_crops_per_track=100,
					batch_size=64, allow_duplicate_assignments=False,
					max_crops=DEFAULT_MAX_CROPS, use_rgb=False):
	"""Train, assign identities, and return the prediction CSV path."""
	_require_torch()
	if num_individuals < 2:
		raise ValueError('num_individuals must be at least 2.')
	if epochs < 1:
		raise ValueError('epochs must be at least 1.')
	if max_crops < 0:
		raise ValueError('max_crops must be zero (unlimited) or positive.')
	rng = random.Random(seed)
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)

	output_dir = Path(output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	print(f'Contrastive identity: reading manifest {manifest}', flush=True)
	rows = _read_manifest(manifest)
	indices_by_track, negative_pairs = _track_metadata(rows)
	print(
		f'Found {len(rows)} detections in {len(indices_by_track)} tracks; '
		f'{len(negative_pairs)} coexisting track pairs',
		flush=True,
	)
	selected = _sample_indices(indices_by_track, max_crops_per_track, max_crops)
	input_channels = 3 if use_rgb else 1
	input_color = 'RGB' if use_rgb else 'grayscale'
	storage_gib = len(selected) * input_channels * INPUT_SIZE * INPUT_SIZE / 1024 ** 3
	print(
		f'Loading {len(selected):,} representative identity crops '
		f'as {input_color} ({storage_gib:.2f} GiB uint8 storage)...',
		flush=True,
	)
	crops = _load_crops(rows, selected, input_channels)
	run_device = _device(device)
	print(f'Using {run_device} for contrastive learning', flush=True)
	model = IdentityEncoder(input_channels=input_channels).to(run_device)
	if parent_checkpoint:
		checkpoint = torch.load(parent_checkpoint, map_location=run_device)
		_load_parent_state(model, checkpoint, input_channels)
		print(f'Initialized contrastive model from parent: {parent_checkpoint}', flush=True)

	_train(model, crops, indices_by_track, negative_pairs, run_device, epochs, batch_size, rng)
	checkpoint_path = output_dir / 'contrastive_identity.pt'
	torch.save({
		'model_state': model.state_dict(),
		'input_size': INPUT_SIZE,
		'embedding_dim': EMBEDDING_DIM,
		'input_channels': input_channels,
		'input_color': input_color,
		'num_individuals': num_individuals,
		'allow_duplicate_assignments': allow_duplicate_assignments,
		'max_crops': max_crops,
	}, checkpoint_path)

	print(f'Computing embeddings for {len(indices_by_track)} tracks...', flush=True)
	embeddings = _track_embeddings(model, crops, indices_by_track, run_device, batch_size)
	tracks = sorted(embeddings)
	vectors = np.stack([embeddings[track] for track in tracks])
	if allow_duplicate_assignments:
		print('Assigning identities with duplicate coexisting assignments allowed...', flush=True)
		assignments = _kmeans(vectors, num_individuals, rng)
	else:
		print('Assigning identities with coexisting-track constraints...', flush=True)
		track_index = {track: index for index, track in enumerate(tracks)}
		conflicts = [set() for _ in tracks]
		for first, second in negative_pairs:
			first_index = track_index[first]
			second_index = track_index[second]
			conflicts[first_index].add(second_index)
			conflicts[second_index].add(first_index)
		assignments = _constrained_kmeans(vectors, num_individuals, conflicts, rng)
	unassigned = int(np.sum(assignments < 0))
	print(
		f'Identity assignment complete: {len(assignments) - unassigned} assigned, '
		f'{unassigned} unassigned (-1)',
		flush=True,
	)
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
	parser.add_argument(
		'--rgb', action='store_true',
		help='Use RGB crops instead of the default grayscale crops.',
	)
	parser.add_argument(
		'--max-crops', type=int, default=DEFAULT_MAX_CROPS,
		help='Global representative crop cap; 0 disables the cap.',
	)
	parser.add_argument(
		'--allow-duplicate-assignments', action='store_true',
		help='Allow tracks visible in the same frame to receive the same identity.',
	)
	args = parser.parse_args()
	run_contrastive(
		args.manifest, args.output_dir, args.num_individuals,
		args.parent_checkpoint, args.epochs, args.device,
		allow_duplicate_assignments=args.allow_duplicate_assignments,
		max_crops=args.max_crops,
		use_rgb=args.rgb,
	)


if __name__ == '__main__':
	main()

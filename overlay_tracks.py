#!/usr/bin/env python3
"""Render BehaveAI tracks or identity predictions over their source video.

Example::

    python overlay_tracks.py --video input.mp4 --tracks identity_predictions.csv \
        --output identities.mp4 -ss 300 -t 60

Raw ``*_tracking.csv`` files are also accepted. Predicted identities are used
when the input contains them; pass ``--no-identities`` to force track labels.

Times supplied to ``-ss`` and ``-t`` are in seconds. When ``-t`` is omitted,
rendering continues from the start time to the end of the video.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2


COLORS = (
	(56, 56, 255),
	(255, 157, 151),
	(60, 220, 60),
	(255, 180, 0),
	(210, 80, 220),
	(0, 215, 255),
	(255, 120, 40),
	(80, 220, 220),
	(180, 120, 255),
	(120, 255, 160),
	(255, 200, 120),
	(170, 170, 255),
)


def format_duration(seconds):
	seconds = max(0, int(round(seconds)))
	hours, remainder = divmod(seconds, 3600)
	minutes, seconds = divmod(remainder, 60)
	if hours:
		return f'{hours:d}h {minutes:02d}m {seconds:02d}s'
	if minutes:
		return f'{minutes:d}m {seconds:02d}s'
	return f'{seconds:d}s'


def load_tracks(path, video, no_identities=False):
	"""Load track rows for one source video, indexed by one-based frame number."""
	video = Path(video).resolve()
	rows_by_frame = defaultdict(list)
	with Path(path).open(newline='', encoding='utf-8') as handle:
		reader = csv.DictReader(handle)
		fields = set(reader.fieldnames or ())
		if 'frame' not in fields:
			raise ValueError('Track CSV is missing the frame column.')
		has_bbox = {'x1', 'y1', 'x2', 'y2'}.issubset(fields)
		has_centroid = {'x', 'y'}.issubset(fields)
		if not has_bbox and not has_centroid:
			raise ValueError(
				'Track CSV needs either x1,y1,x2,y2 boxes or x,y centroids.'
			)
		track_field = next(
			(name for name in ('track_id', 'original_id', 'id') if name in fields),
			None,
		)
		if track_field is None:
			raise ValueError('Track CSV is missing a track_id, original_id, or id column.')
		use_identities = 'predicted_identity' in fields and not no_identities
		for row in reader:
			if row.get('source_video') and Path(row['source_video']).resolve() != video:
				continue
			detection = {
				'track_id': row[track_field],
				'identity': int(row['predicted_identity']) if use_identities else None,
			}
			if has_bbox:
				detection['bbox'] = tuple(
					int(float(row[name])) for name in ('x1', 'y1', 'x2', 'y2')
				)
			else:
				detection['centroid'] = tuple(
					int(round(float(row[name]))) for name in ('x', 'y')
				)
			rows_by_frame[int(row['frame'])].append(detection)
	if not rows_by_frame:
		raise ValueError(f'No tracks in {path} match source video {video}')
	return rows_by_frame, use_identities


def draw_label(frame, detection, show_track_ids=False):
	identity = detection['identity']
	track_id = detection['track_id']
	if identity is not None and identity < 0:
		color = (150, 150, 150)
		label = 'ID ?'
	elif identity is not None:
		color = COLORS[identity % len(COLORS)]
		label = f'ID {identity}'
	else:
		try:
			color_index = int(float(track_id))
		except (TypeError, ValueError):
			color_index = sum(ord(character) for character in str(track_id))
		color = COLORS[color_index % len(COLORS)]
		label = f'Track {track_id}'
	if show_track_ids and identity is not None:
		label += f'  track {track_id}'

	height, width = frame.shape[:2]
	thickness = max(2, round(min(width, height) / 700))
	font_scale = max(0.5, min(width, height) / 1400)
	if 'bbox' in detection:
		x1, y1, x2, y2 = detection['bbox']
		x1 = max(0, min(width - 1, x1))
		x2 = max(0, min(width - 1, x2))
		y1 = max(0, min(height - 1, y1))
		y2 = max(0, min(height - 1, y2))
		cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
		text_x, label_anchor_y = x1, y1
	else:
		x, y = detection['centroid']
		x = max(0, min(width - 1, x))
		y = max(0, min(height - 1, y))
		radius = max(4, thickness * 2)
		cv2.circle(frame, (x, y), radius, color, -1)
		text_x, label_anchor_y = min(width - 1, x + radius + 2), y

	(text_width, text_height), baseline = cv2.getTextSize(
		label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
	text_x = max(0, min(width - text_width - 6, text_x))
	text_y = max(text_height + baseline + 2, label_anchor_y)
	text_y = min(height - 3, text_y)
	cv2.rectangle(
		frame,
		(text_x, text_y - text_height - baseline - 4),
		(min(width - 1, text_x + text_width + 6), text_y + 2),
		color,
		-1,
	)
	cv2.putText(
		frame,
		label,
		(text_x + 3, text_y - baseline),
		cv2.FONT_HERSHEY_SIMPLEX,
		font_scale,
		(0, 0, 0),
		thickness,
		cv2.LINE_AA,
	)


def render_overlay(args):
	if args.ss < 0:
		raise ValueError('-ss cannot be negative')
	if args.duration is not None and args.duration <= 0:
		raise ValueError('-t must be greater than zero')

	video_path = Path(args.video).resolve()
	output_path = Path(args.output)
	if output_path.resolve() == video_path:
		raise ValueError('Output path must differ from the source video')
	tracks, use_identities = load_tracks(args.tracks, video_path, args.no_identities)
	mode = 'identities' if use_identities else 'tracks'
	print(f'Rendering {mode} from {args.tracks}', flush=True)

	capture = cv2.VideoCapture(str(video_path))
	if not capture.isOpened():
		raise RuntimeError(f'Could not open source video: {video_path}')
	fps = capture.get(cv2.CAP_PROP_FPS)
	width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
	height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
	total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
	if fps <= 0 or width <= 0 or height <= 0 or total_frames <= 0:
		capture.release()
		raise RuntimeError('Source video reports invalid dimensions, frame rate, or length')

	start_frame = min(total_frames, int(round(args.ss * fps)))
	if args.duration is None:
		end_frame = total_frames
	else:
		end_frame = min(total_frames, start_frame + int(round(args.duration * fps)))
	frames_to_render = end_frame - start_frame
	if frames_to_render <= 0:
		capture.release()
		raise ValueError('The selected interval contains no video frames')

	output_path.parent.mkdir(parents=True, exist_ok=True)
	writer = cv2.VideoWriter(
		str(output_path),
		cv2.VideoWriter_fourcc(*args.codec),
		fps,
		(width, height),
	)
	if not writer.isOpened():
		capture.release()
		raise RuntimeError(
			f'Could not open output video {output_path} with codec {args.codec}'
		)

	capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
	started = perf_counter()
	last_report = started
	completed = 0
	try:
		for zero_based_frame in range(start_frame, end_frame):
			ok, frame = capture.read()
			if not ok:
				print(f'Warning: decoding stopped at frame {zero_based_frame + 1}')
				break
			for detection in tracks.get(zero_based_frame + 1, ()):
				draw_label(frame, detection, args.show_track_ids)
			writer.write(frame)
			completed += 1

			now = perf_counter()
			if completed == 1 or completed == frames_to_render or now - last_report >= 10:
				elapsed = now - started
				rate = completed / elapsed if elapsed else 0
				eta = (frames_to_render - completed) / rate if rate else 0
				print(
					f'Rendered {completed}/{frames_to_render} frames '
					f'({completed / frames_to_render:.1%}); '
					f'elapsed {format_duration(elapsed)}, ETA {format_duration(eta)}',
					flush=True,
				)
				last_report = now
	finally:
		capture.release()
		writer.release()

	print(f'Saved track overlay: {output_path}')


def build_parser():
	parser = argparse.ArgumentParser(
		description='Overlay raw tracks or predicted identities on a video.',
		formatter_class=argparse.ArgumentDefaultsHelpFormatter,
	)
	parser.add_argument('--video', required=True, help='source video')
	parser.add_argument(
		'--tracks', '--predictions', dest='tracks', required=True,
		help='raw tracking CSV or identity_predictions.csv',
	)
	parser.add_argument('--output', required=True, help='output overlay video')
	parser.add_argument('-ss', type=float, default=0.0, help='start time in seconds')
	parser.add_argument(
		'-t', dest='duration', type=float,
		help='duration in seconds; omit to render through the end',
	)
	parser.add_argument(
		'--codec', default='mp4v',
		help='four-character OpenCV output codec',
	)
	parser.add_argument(
		'--show-track-ids', action='store_true',
		help='include source track IDs alongside predicted identities',
	)
	parser.add_argument(
		'--no-identities', action='store_true',
		help='show track IDs even when predicted identities are available',
	)
	return parser


def main():
	render_overlay(build_parser().parse_args())


if __name__ == '__main__':
	main()

# 🎬 Video Frame Reconstructor

Automatically reconstruct the correct frame order of scrambled videos using computer vision and optimization algorithms.

## Overview

This tool takes a video with randomly shuffled frames and reconstructs the original sequence by analyzing frame-to-frame similarity. It uses a multi-strategy approach with parallel processing to efficiently handle videos of various lengths and types.

## Features

- **🚀 Parallel Processing**: Utilizes all CPU cores for fast similarity matrix computation
- **🎯 Multi-Strategy Candidate Generation**: Tests multiple starting points and selects the best sequence
- **🔧 2-Opt Optimization**: Uses traveling salesman problem algorithms to refine the frame order
- **📊 Downsampling**: Works on reduced resolution frames (160x90) for speed without sacrificing accuracy
- **💾 Progress Tracking**: Real-time progress updates with ETA estimates

### Requirements

Python 3.6 or higher

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/KavishaHaswani/umjumble_video_frames.git
cd unjumble_video_frames
```

2. **Create a virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Prepare Your Video

Place your original video in the project directory and name it `input.mp4`, or modify the path in the scripts.

### Step 2: Scramble the Video (Optional)

If you need to create a scrambled video for testing:

```bash
python scramble_video.py
```

This will:
- Read `input.mp4`
- Randomly shuffle all frames
- Save as `jumbled.mp4`

### Step 3: Reconstruct the Video

```bash
python reconstruct.py jumbled.mp4
```

Or specify a custom output path:

```bash
python reconstruct.py jumbled.mp4 -o reconstructed.mp4
```

### Command Line Arguments

- `input_video` (required): Path to the scrambled video file
- `-o, --output` (optional): Output path for reconstructed video (default: `reconstructed_video.mp4`)

## How It Works

### 1. Frame Loading
- Loads all frames from the input video
- Creates downsampled versions (160x90) for faster processing
- Preserves original frames for final output

### 2. Similarity Matrix Construction
- Computes pairwise similarity between all frames using:
  - **Normalized cross-correlation** (60% weight): Measures structural similarity between frames
  - **Pixel difference** (40% weight): Measures direct appearance similarity
- **Why these weights?** Through experimentation, 60/40 balances robustness to lighting changes (correlation) with sensitivity to actual content differences (pixel diff). Correlation alone can miss subtle changes; pixel difference alone is too sensitive to brightness variations.
- Uses parallel processing across all CPU cores
- Complexity: O(n²) where n = number of frames

### 3. Multi-Strategy Candidate Generation

Tests three different starting strategies:

1. **Low Average Similarity**: Starts from the most isolated frame (likely an endpoint)
2. **High Variance**: Starts from frame with most diverse similarity pattern
3. **Unique Neighbor**: Starts from frame with strongest single connection

Each strategy greedily builds a sequence by:
- Starting from the chosen frame
- Repeatedly selecting the most similar unused frame
- Continuing until all frames are placed

### 4. 2-Opt Optimization
Checks if reversing any sequence of frames gives better result.

### 5. Video Export
- Saves reconstructed sequence at 30 FPS
- Uses original full-resolution frames
- Outputs as MP4 with mp4v codec

## Algorithm Details

### Similarity Metric

For two frames f1 and f2:

```
correlation = mean((f1_normalized) * (f2_normalized))
pixel_diff = 1 - mean(|f1 - f2|) / 255
similarity = 0.6 * correlation + 0.4 * pixel_diff
```

Where normalized frames have zero mean and unit variance.

### Greedy Sequence Building

```python
sequence = [start_frame]
while frames_remaining:
    next_frame = most_similar_to(current_frame, unused_frames)
    sequence.append(next_frame)
    current_frame = next_frame
```

### 2-Opt Optimization

For each pair of positions:
```
if similarity(seq[i-1], seq[j-1]) + similarity(seq[i], seq[j]) 
   > similarity(seq[i-1], seq[i]) + similarity(seq[j-1], seq[j]):
    reverse seq[i:j]
```

## Performance

**Typical Performance** (on modern CPU):
- 100 frames: ~10-30 seconds
- 500 frames: ~2-5 minutes
- 1000 frames: ~10-20 minutes

Performance scales as O(n²) for similarity matrix construction and O(n² × k) for optimization where k is number of iterations.

## Project Structure

```
video-frame-reconstructor/
├── reconstruct.py   # Main reconstruction script
├── scramble_video.py        # Helper script to scramble videos
├── requirements.txt         # Python dependencies
├── input.mp4               # Your original video (place here)
├── jumbled.mp4             # Scrambled video (generated or place)
└── reconstructed_video.mp4 # Output (generated)
```

## Best Practices

### Works Well On:
- ✅ Walking/running videos with continuous motion
- ✅ Action sequences with varied frames
- ✅ Videos with distinct frame-to-frame changes
- ✅ Panning/tracking shots

### Challenging Cases:
- ⚠️ Videos with many similar frames (e.g., static scenes)
- ⚠️ Countdown sequences with rotating elements (numbers look similar)
- ⚠️ Time-lapses with repetitive patterns
- ⚠️ Videos with abrupt scene changes

### Tips for Better Results:
1. Videos with 100-500 frames work best
2. Ensure frames are sufficiently different from each other
3. Continuous motion sequences yield better results than static content
4. Higher resolution input videos don't necessarily improve results (due to downsampling)

## Limitations

- **Memory Usage**: Loads all frames into memory; may struggle with very long videos (1000+ frames)
- **Processing Time**: Quadratic complexity makes very long videos slow
- **Assumption**: Assumes consecutive frames should be visually similar
- **Direction Ambiguity**: Cannot determine if sequence should be forward or reverse

## Future Improvements

Potential enhancements:
- Optical flow analysis for motion continuity
- Temporal direction detection (forward vs reverse)
- Adaptive similarity metrics based on video type
- Chunk-based processing for longer videos
- GPU acceleration for similarity computation

## Troubleshooting

**Video won't load:**
- Ensure the video file is in a supported format (MP4, AVI, MOV)
- Check that OpenCV is properly installed: `python -c "import cv2; print(cv2.__version__)"`

**Out of memory errors:**
- Try a shorter video (< 500 frames)
- Close other applications
- Use a machine with more RAM

**Poor reconstruction quality:**
- Video may have too many similar frames
- Try a video with more continuous motion
- Check that frames are actually different from each other

## License

MIT License - Free to use and modify

## Contributing

Contributions welcome! Areas for improvement:
- Better similarity metrics for specific video types
- More efficient optimization algorithms
- Support for extremely long videos
- Automatic quality assessment of reconstructed sequences

---

**Note**: This tool works best on videos where consecutive frames have high visual similarity. Videos with large jumps between frames or highly repetitive content may not reconstruct perfectly.
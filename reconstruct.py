import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import json

class FrameReconstructor:
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.frames = []
        self.frames_small = []
        
    def load_frames(self) -> List[np.ndarray]:
        """Load all frames from the video."""
        print("📼 Loading frames from video...")
        cap = cv2.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.video_path}")
        
        frames = []
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        
        cap.release()
        self.frames = frames
        self.frames_small = [cv2.resize(f, (160, 90)) for f in frames]
        return frames
    
    @staticmethod
    def compute_similarity(idx_pair):
        """Compute similarity between two frames."""
        i, j, f1, f2 = idx_pair
        
        g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        mean1, std1 = g1.mean(), g1.std()
        mean2, std2 = g2.mean(), g2.std()
        
        if std1 < 1e-8 or std2 < 1e-8:
            return (i, j, 0.0)
        
        g1_norm = (g1 - mean1) / std1
        g2_norm = (g2 - mean2) / std2
        correlation = np.mean(g1_norm * g2_norm)
        
        pixel_diff = 1.0 - (np.mean(np.abs(g1 - g2)) / 255.0)
        
        similarity = 0.6 * correlation + 0.4 * pixel_diff
        
        return (i, j, similarity)
    
    def build_similarity_matrix_parallel(self) -> np.ndarray:
        """Build similarity matrix using parallel processing."""
        n_frames = len(self.frames)
        print(f"\n🔄 Building similarity matrix ({n_frames} frames)...")
        
        n_processes = mp.cpu_count()
        similarity_matrix = np.zeros((n_frames, n_frames))
        
        tasks = []
        for i in range(n_frames):
            for j in range(i + 1, n_frames):
                tasks.append((i, j, self.frames_small[i], self.frames_small[j]))
        
        completed = 0
        last_percent = 0
        
        with ProcessPoolExecutor(max_workers=n_processes) as executor:
            futures = {executor.submit(self.compute_similarity, task): task for task in tasks}
            
            for future in as_completed(futures):
                i, j, sim = future.result()
                similarity_matrix[i, j] = sim
                similarity_matrix[j, i] = sim
                
                completed += 1
                percent = int(100 * completed / len(tasks))
                
                if percent > last_percent and percent % 10 == 0:
                    last_percent = percent
        
        print(f"✅ Matrix complete!")
        return similarity_matrix
    
    def evaluate_sequence(self, sequence: List[int], similarity_matrix: np.ndarray) -> float:
        """Calculate average consecutive similarity."""
        if len(sequence) < 2:
            return 0
        total = sum(similarity_matrix[sequence[i], sequence[i+1]] for i in range(len(sequence) - 1))
        return total / (len(sequence) - 1)
    
    def build_from_start(self, start_idx: int, similarity_matrix: np.ndarray) -> List[int]:
        """Build sequence greedily from a starting point."""
        n_frames = len(self.frames)
        sequence = [start_idx]
        used = {start_idx}
        current = start_idx
        
        for _ in range(n_frames - 1):
            best_idx = None
            best_sim = -1
            
            for i in range(n_frames):
                if i not in used and similarity_matrix[current, i] > best_sim:
                    best_sim = similarity_matrix[current, i]
                    best_idx = i
            
            if best_idx is None:
                print("Problem in build_from_start function.")
                break
                
            sequence.append(best_idx)
            used.add(best_idx)
            current = best_idx
        
        return sequence
    
    def build_multiple_candidates(self, similarity_matrix: np.ndarray) -> List[List[int]]:
        """Build multiple candidate sequences using different strategies."""
        n_frames = len(self.frames)
        print(f"\n🎯 Building multiple candidate sequences...")
        
        candidates = []
        
        # Strategy 1: Start from frame with lowest average similarity
        avg_sims = np.mean(similarity_matrix, axis=1)
        start1 = np.argmin(avg_sims)
        print(f"   Strategy 1: Start from frame {start1} (lowest avg similarity)")
        seq1 = self.build_from_start(start1, similarity_matrix)
        candidates.append(("Low avg sim", seq1))
        
        # Strategy 2: Start from frame with highest variance
        var_sims = np.var(similarity_matrix, axis=1)
        start2 = np.argmax(var_sims)
        print(f"   Strategy 2: Start from frame {start2} (highest variance)")
        seq2 = self.build_from_start(start2, similarity_matrix)
        candidates.append(("High variance", seq2))
        
        # Strategy 3: Start from frame with most "unique" similarity pattern
        uniqueness = []
        for i in range(n_frames):
            sims = similarity_matrix[i].copy()
            sims[i] = 0
            top1 = np.max(sims)
            sims[np.argmax(sims)] = 0
            top2 = np.max(sims)
            uniqueness.append(top1 - top2)  # Difference between best and 2nd best
        
        start3 = np.argmax(uniqueness)
        print(f"   Strategy 3: Start from frame {start3} (most unique neighbor)")
        seq3 = self.build_from_start(start3, similarity_matrix)
        candidates.append(("Unique neighbor", seq3))
        
        print(f"   Generated {len(candidates)} candidate sequences")
        
        # Evaluate all candidates
        print(f"\n📊 Evaluating candidates...")
        best_score = -1
        best_candidate = None
        
        for name, seq in candidates:
            if len(seq) == n_frames:
                score = self.evaluate_sequence(seq, similarity_matrix)
                print(f"      {name}: {score}")
                if score > best_score:
                    best_score = score
                    best_candidate = (name, seq)
        
        print(f"\n✅ Best candidate: {best_candidate[0]} (score: {best_score:.4f})")
        return best_candidate[1]
    
    def aggressive_2opt(self, sequence: List[int], similarity_matrix: np.ndarray) -> List[int]:
        """Very aggressive 2-opt that checks everything."""
        print(f"\nAggressive 2-opt optimization...")
        
        n = len(sequence)
        fixes = 1
        iteration = 0
        
        while fixes and iteration < 20:
            iteration += 1
            fixes = 0
            
            for i in range(1, n - 1):
                for j in range(i + 2, n):
                    if j - i > 100:
                        continue
                    
                    current = (similarity_matrix[sequence[i-1], sequence[i]] + similarity_matrix[sequence[j-1], sequence[j]])
                    
                    new = (similarity_matrix[sequence[i-1], sequence[j-1]] + similarity_matrix[sequence[i], sequence[j]])
                    
                    if new > current:
                        sequence[i:j] = reversed(sequence[i:j])
                        fixes += 1
            
            if fixes > 0:
                print(f"   Iteration {iteration}: {fixes} improvements")
        
        score = self.evaluate_sequence(sequence, similarity_matrix)
        print(f"\nFinal score: {score:.4f}")
        return sequence
    
    def save_video(self, frame_sequence: List[int], output_path: str):
        """Save reconstructed video at 30 FPS."""
        print(f"\n💾 Saving video...")
        height, width = self.frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, 30.0, (width, height))
        for idx in frame_sequence:
            out.write(self.frames[idx])
        out.release()
    
    def run(self, output_path: str = 'reconstructed_video.mp4'):
        """Main execution pipeline"""
        self.load_frames()
        similarity_matrix = self.build_similarity_matrix_parallel()
        sequence = self.build_multiple_candidates(similarity_matrix)
        sequence = self.aggressive_2opt(sequence, similarity_matrix)
        self.save_video(sequence, output_path)

def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('input_video')
    parser.add_argument('-o', '--output', default='reconstructed_video.mp4')
    args = parser.parse_args()
    
    reconstructor = FrameReconstructor(args.input_video)
    reconstructor.run(args.output)

if __name__ == '__main__':
    main()
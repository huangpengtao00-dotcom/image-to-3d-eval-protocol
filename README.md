# Do Image-to-3D Rankings Survive the Evaluation Protocol?

Pengtao Huang, Zixu Lin, Jiangtao Liu, Tao Liu, Zihan Zhao

[Paper (PDF)](paper.pdf), preprint, December 2026

Image-to-3D generators are compared by geometry scores. Before scoring, an output is usually resized and aligned to the reference. How this is done can
decide the comparison. If each mesh is scaled by its own bounding box and then aligned rigidly, the score depends on how the reference is oriented:
the size of a box changes when a mesh is rotated, and rotating it back afterwards does not undo that. When the alignment also fits a scale, the order of the
generators in our tests hardly depends on the orientation.

`score_shapes.py` computes both scores from folders of meshes, so that a paper can report them next to each other.

## Usage

```bash
pip install -r requirements.txt
python score_shapes.py --references refs/ \
    --predictions modelA=outA_seed0,outA_seed1 --predictions modelB=outB --out scores.csv
```

`refs/` holds one mesh per object (`.glb`, `.gltf`, `.obj`, `.ply`, `.stl` or `.off`). Every prediction folder holds one mesh per object under the same file name.
Several folders for one model are several generation seeds. The script prints the mean Chamfer distance and F-score of every model after rigid alignment and with
a fitted scale, both rankings, and the pairs whose order changes. `scores.csv` has one row per object, model, seed and alignment.
Scores are averaged over the seeds. A reference without a prediction, or an unreadable mesh, stops the run; predictions without a reference are not scored, and
their number is printed. One pair of meshes takes about 8 seconds on one CPU core.

What it does with each pair of meshes:

1. Prediction and reference are centred on their bounding boxes and divided by the longest edge.
2. The prediction is turned to the best of 24 axis-aligned rotations and refined by ICP, once rigidly and once with one fitted scale.
3. Chamfer distance (not squared, average of the two directions) compares 10,000 points per surface.
4. F-score (out of 100, threshold 0.5% of the longest edge) compares 200,000 points of each surface with 1,000,000 of the other. With few points even an exact copy
   scores far below 100, because the nearest sampled point is often farther away than the threshold.

The references are used as they are in the folder. State in the paper how they are oriented: as stored in the dataset, rotated to face the input camera, or also
tilted like it.

A fitted scale compares shapes. It does not count a wrong size, and it can make up for part of a wrong proportion, so report the score after rigid alignment as well.

## License

The script is released under the MIT license (`LICENSE`). The license does not cover the paper.

## Citation

```bibtex
@misc{huang2026rankings,
  title  = {Do Image-to-3D Rankings Survive the Evaluation Protocol?},
  author = {Huang, Pengtao and Lin, Zixu and Liu, Jiangtao and Liu, Tao and Zhao, Zihan},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/huangpengtao00-dotcom/image-to-3d-eval-protocol}
}
```

An earlier version of this preprint had the title "When Does a 3D Generation Comparison Count? Classifying Model Comparisons over a Family of Evaluation Protocols".

# Keep hands on props and reduce cel jitter

These two local Python helpers work with any renderer that accepts a target or a drawing position. They use NumPy. Both require a director to place the contacts or mark the landmarks.

## Reproduce the test

From the root of the repository or the extracted example package, run

```sh
python3 -m pip install numpy
python3 examples/contact.py
python3 -m unittest discover -s tests
```

The example writes `out/contact/rim.csv` and `out/contact/anchors.csv`. The first is a 40.5 mm radius rim with nine authored positions spaced 24 frames apart over 3.2 seconds at 60 Hz. Both tracks agree at all nine keys. Connecting the points with straight lines gives a maximum distance of about 9.69 mm from the rim. Following the angle stays within numerical precision in this model. This measures the mathematical tip. Inspect the entire hand for visible clipping and check the camera view separately.

## Plan the drawing and the contact separately

Ask for a consistent silhouette at approach, touch, fastest movement, release and rest. For example, ask for a fixed camera and a single right hand with index extended, adjacent fingers relaxed, a visible wrist and clear space around the fingertip. Tell the artist the order of frames. Supply a prop reference. Check the drawings before fitting. Use separate artwork or a rig when part of a hand passes behind a rim.

1. Place a reference circle in 3D. Pick the center, the plane normal, a direction for angle zero and the radius. Keep units consistent. The plane needs calibration or artistic placement. One still cannot determine its depth.
2. Animate the unwrapped angle θ. For a full turn, use θ = θ₀ + 2π(10u³ − 15u⁴ + 6u⁵) for normalized time u. The finger starts and stops with zero velocity and acceleration. Splitting a motion into many eased segments can make it stop at every drawing. Ease only where the performance pauses.
3. Use `target, frame = rim.sample(theta, lift)`. Positive lift along the normal allows approach and release. Use `frame @ local_offset` for a grip that rotates with the rim or supply a world-space wrist-to-tip offset for an independently directed hand.
4. Feed the target into `solve(root, target, offset, lengths, pole, previous)`. This intersects two spheres and transports the elbow plane by the shortest rotation between successive aim directions. Reuse the last pose on each frame. Start over at cuts. An unreachable target raises an error by default. With `strict=False`, inspect `pose.miss` before using the result.
5. Project the elbow, wrist, tip and prop through the same camera. Drive a mesh or joint targets and check occlusion, hand orientation and reach. The solver has no automatic joint limits, collision mesh, hand detector or material simulation.

## Stabilize a pose sheet

Choose a stable anatomical point such as the bridge of the nose. Measure its coordinates in every drawing on the same canvas. A blink moves an eyelid deliberately, so avoid using its edge. Pass drawing starts in **frames**, including zero. Run `register_cels(starts, anchors, frames, fps=60, window=.12, pins=[2])` to lock the third pose as well as the first and last. The return values are the fitted landmark positions and the translation to add to each held drawing, in the same units as the input.

The fit balances distance from the marked positions against the sum of squared third differences of the path, a discrete jerk penalty. Increase the time window to suppress stronger jitter. Lower it for snappier acting. Work per shot and use a new fit after each hard cut. Translate the character before camera projection. Use a clean background when possible. On a full frame, reserve overscan and check the background for movement. This registration preserves each expression. It cannot draw an unseen pose, correct a deformed hand or infer a mouth shape from a voice.

## Use registration in a scene

Put a `register` block on a timed `poses` layer in a `motion`, `continuous` or `hybrid` scene. Here is a complete scene for three same-size drawings of 320 × 480 pixels.

```json
{
  "width": 256, "height": 400, "fps": 60, "frames": 48,
  "layers": [{
    "id": "laugh",
    "poses": ["smile.png", "laugh.png", "rest.png"],
    "keys": [{"f": 0, "pose": 0}, {"f": 10, "pose": 1}, {"f": 28, "pose": 2}],
    "register": {"marks": [[117, 120], [121, 98], [119, 123]], "pins": [1], "window": 0.09}
  }]
}
```

Save next to the drawings as `scene.json` and run `python3 scripts/nb3_video.py motion scene.json -o out/laugh.mp4` from that folder if it is the project root. The marks are source pixel coordinates measured from top left, one pair per file in `poses`. Pins index the sequence of timed drawings starting from zero, including the drawing at layer entry. A repeated file can appear at several different times. The correction follows the scale and rotation of the layer, and its children inherit it. Automatic cycling and IK on the same layer are excluded. Put the drawing layer under a rig when needed.

The implementation solves a symmetric banded system. Each third difference touches four adjacent frames, so only four diagonals need to be stored. Memory and solve time grow linearly with shot length. The tests compare this implementation to dense least squares on short clips.

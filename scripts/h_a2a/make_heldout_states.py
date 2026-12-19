"""
Held-out initial states for Pick-Place Bowl (proposal: 100 new states, shared by every method and seed).

The task file holds the 50 demonstration initial states. We sample new ones from the same ranges:
  bowl  x, y ~ U(-0.025, 0.025)                (file: x in [-0.024, 0.024], y in [-0.023, 0.025])
  plate x    ~ U(-0.025, 0.025), y ~ U(0.225, 0.275)   (file: x in [-0.025, 0.025], y in [0.226, 0.274])
  arm joints ~ N(mean_j, std_j) of the file, clipped to the file's [min_j, max_j]   (std ~ 0.02 rad)
  everything else (z, orientations, fingers, cabinet) copied from demo 0, constant in the file.
Written as a v2 trajectory file so metasim's get_traj reads it like the task's own file
(actions/states are copies of demo 0 and are never used).

    python scripts/h_a2a/make_heldout_states.py            # writes <task>_heldout100_v2.pkl (get_traj needs the _v2.pkl ending), seed 20261213
"""

import argparse
import copy
import pathlib
import pickle

import numpy as np

TASK_FILE = "roboverse_data/trajs/libero90/libero_90_kitchen_scene1_put_the_black_bowl_on_the_plate_traj_v2.pkl"
BOWL, PLATE, ROBOT = "akita_black_bowl", "plate", "franka"
ARM = [f"panda_joint{i}" for i in range(1, 8)]
BOWL_XY = ((-0.025, 0.025), (-0.025, 0.025))
PLATE_XY = ((-0.025, 0.025), (0.225, 0.275))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_file", default=TASK_FILE)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    src = pathlib.Path(args.task_file)
    data = pickle.load(open(src, "rb"))
    eps = data[ROBOT]
    rng = np.random.default_rng(args.seed)

    joints = np.array([[np.asarray(e["init_state"][ROBOT]["dof_pos"][j]).reshape(-1)[0] for j in ARM] for e in eps])
    j_mean, j_std, j_min, j_max = joints.mean(0), joints.std(0), joints.min(0), joints.max(0)
    train_bowl = np.array([np.asarray(e["init_state"][BOWL]["pos"])[:2] for e in eps])
    train_plate = np.array([np.asarray(e["init_state"][PLATE]["pos"])[:2] for e in eps])

    new_eps, bowls, plates = [], [], []
    for _ in range(args.n):
        ep = copy.deepcopy(eps[0])
        s = ep["init_state"]
        bx, by = rng.uniform(*BOWL_XY[0]), rng.uniform(*BOWL_XY[1])
        px, py = rng.uniform(*PLATE_XY[0]), rng.uniform(*PLATE_XY[1])
        s[BOWL]["pos"] = [float(bx), float(by), float(np.asarray(s[BOWL]["pos"])[2])]
        s[PLATE]["pos"] = [float(px), float(py), float(np.asarray(s[PLATE]["pos"])[2])]
        q = np.clip(rng.normal(j_mean, j_std), j_min, j_max)
        for j, v in zip(ARM, q):
            old = s[ROBOT]["dof_pos"][j]
            s[ROBOT]["dof_pos"][j] = np.asarray([v], dtype=np.asarray(old).dtype)
        new_eps.append(ep)
        bowls.append([bx, by])
        plates.append([px, py])

    bowls, plates = np.array(bowls), np.array(plates)
    # how far is each new state from the closest demonstration (bowl and plate xy together)?
    d = np.sqrt(((bowls[:, None] - train_bowl[None]) ** 2).sum(-1) + ((plates[:, None] - train_plate[None]) ** 2).sum(-1))
    nn = d.min(1)

    out = pathlib.Path(args.out) if args.out else src.with_name(src.stem.removesuffix("_v2") + f"_heldout{args.n}_v2.pkl")
    meta = dict(data.get("metadata", {}))
    meta.update(
        {
            "num_episodes": args.n,
            "heldout_of": src.name,
            "seed": args.seed,
            "sampling": "bowl xy U(+-0.025); plate x U(+-0.025), y U(0.225,0.275); arm joints N(file mean, file std) clipped to file range",
        }
    )
    pickle.dump({ROBOT: new_eps, "metadata": meta}, open(out, "wb"))
    print(f"wrote {out} ({args.n} states, seed {args.seed})")
    print(f"bowl  x [{bowls[:, 0].min():+.3f}, {bowls[:, 0].max():+.3f}] y [{bowls[:, 1].min():+.3f}, {bowls[:, 1].max():+.3f}]")
    print(f"plate x [{plates[:, 0].min():+.3f}, {plates[:, 0].max():+.3f}] y [{plates[:, 1].min():+.3f}, {plates[:, 1].max():+.3f}]")
    print(f"arm joint std (file -> new): {np.round(j_std, 4).tolist()} -> "
          f"{np.round(np.array([[np.asarray(e['init_state'][ROBOT]['dof_pos'][j]).reshape(-1)[0] for j in ARM] for e in new_eps]).std(0), 4).tolist()}")
    print(f"distance to the closest demonstration (bowl+plate xy): median {np.median(nn)*100:.1f} cm, min {nn.min()*100:.1f} cm")


if __name__ == "__main__":
    main()

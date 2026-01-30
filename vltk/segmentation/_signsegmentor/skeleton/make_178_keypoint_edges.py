import torch
import numpy as np
import matplotlib.pyplot as plt


from plot_pose import plot_pose
from skeleton_media_pipe import ALL_EDGES


if __name__ == "__main__":
    pose = torch.load("./tmp_poses.pt")
    mapping = [
        0,
        3,
        1,
        4,
        2,
        5,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32,
        33,
        34,
        35,
        36,
        37,
        38,
        39,
        40,
        41,
        42,
        43,
        44,
        45,
        46,
        47,
        48,
        49,
        50,
        51,
        52,
        53,
        54,
        55,
        56,
        57,
        58,
        59,
        60,
    ]

    print("wait")
    required_edges = []
    for edge in ALL_EDGES:
        if edge[0] in mapping and edge[1] in mapping:
            required_edges.append((mapping.index(edge[0]), mapping.index(edge[1])))

    fig = plot_pose(
        pose[0].unsqueeze(0),
        connections=required_edges,
        azim=-80,
        elev=-100,
        show_axes=False,
        is_blank=True,
        title_fontsize=20,
    )

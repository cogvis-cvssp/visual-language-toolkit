import torch
import numpy as np
import matplotlib.pyplot as plt

from colorsys import hls_to_rgb
from mpl_toolkits.mplot3d import Axes3D

from skeleton.skeleton_media_pipe import ALL_EDGES

import matplotlib

# matplotlib.use("TkAgg")  # show plot in window back end
plt.switch_backend("agg")  # don't show plot


def get_palette(
    n: int, hue: float = 0.01, luminance: float = 0.6, saturation: float = 0.65
) -> np.array:
    hues = np.linspace(0, 1, n + 1)[:-1]
    hues += hue
    hues %= 1
    hues -= hues.astype(int)
    palette = [hls_to_rgb(float(hue), luminance, saturation) for hue in hues]
    # palette = torch.tensor(palette)
    palette = np.array(palette)
    return palette


def getDimBox(points):
    """
    points: ... N x DIM
    output:	[[min_d1, max_d1], ..., [min_dN, max_dN]]
    """
    if points.dtype == torch.float16:
        points = points.to(torch.float32)

    is_torch = torch.is_tensor(points[0])
    num_dim = points[0].shape[-1]
    if isinstance(points, list):
        assert is_torch or isinstance(points[0], np.ndarray)
        if is_torch:
            return np.array(
                [
                    [
                        np.median([pts[..., k].min().detach().cpu() for pts in points]),
                        np.median([pts[..., k].max().detach().cpu() for pts in points]),
                    ]
                    for k in range(num_dim)
                ]
            )
        else:
            return np.array(
                [
                    [
                        np.median([pts[..., k].min() for pts in points]),
                        np.median([pts[..., k].max() for pts in points]),
                    ]
                    for k in range(num_dim)
                ]
            )
    else:
        if is_torch:
            points = points.cpu().detach()
        if isinstance(points, np.ndarray):
            return np.array(
                [
                    [
                        np.median(points[..., k].min(-1)[0]),
                        np.median(points[..., k].max(-1)[0]),
                    ]
                    for k in range(num_dim)
                ]
            )
        else:
            return np.array(
                [
                    [
                        points[..., k].min(-1)[0].median(),
                        points[..., k].max(-1)[0].median(),
                    ]
                    for k in range(num_dim)
                ]
            )


def plot_pose(
    poses,
    connections=None,
    azim=0,
    elev=0,
    roll=50,
    save_fname="",
    legend=[],
    dim_box=None,
    title="",
    ax=None,
    is_blank=False,
    s=7,
    lw=3,
    dpi=300,
    show_axes=True,
    legend_fontsize=10,
    title_fontsize=30,
    is_title_below=False,
    black_edge=None,
    black_point=None,
    number_keypoints=False,
    colour="red",
):
    """
    poses : BATCH x NUM_PTS x 3
    connections: BATCH x EDGES or EDGES
    """

    # get colours
    colors_p = get_palette(n=poses.shape[-2])
    if isinstance(colors_p, np.ndarray) and (colors_p > 1).any():
        colors_p = [colors_p.copy() / 255]

    # get colours
    colors_l = get_palette(n=poses.shape[1])
    if isinstance(colors_l, np.ndarray) and (colors_l > 1).any():
        colors_l = [colors_l.copy() / 255]

    # create new plot
    if ax is None:
        plt.close("all")
        fig = plt.figure(figsize=(13.0, 20.0))
        # canvas = FigureCanvas(fig)
        ax = fig.add_subplot(111, projection="3d")
    else:
        if isinstance(ax, Axes3D):
            fig = ax.get_figure()
        else:
            fig = ax
            ax = fig.gca()

    # get bbox
    if dim_box is None:
        dim_box = getDimBox(poses)
    axes_line = [None for _ in range(len(poses))]

    # if not a batch add dim 0
    if len(poses.shape) == 2:
        poses = poses.unsqueeze(dim=0)

    for p, pose_ in enumerate(poses):
        s = [s for _ in range(len(pose_))]
        pose = pose_.cpu().detach().numpy() if torch.is_tensor(pose_) else pose_
        if pose.shape[0] == 176:
            ax.scatter(
                pose[:48, 0], pose[:48, 1], pose[:48, 2], color=colour, marker="o"
            )
            colour = "black"
            ax.scatter(
                pose[48:, 0], pose[48:, 1], pose[48:, 2], color=colour, marker="o", s=5
            )
        else:
            ax.scatter(
                pose[:, 0], pose[:, 1], pose[:, 2], color=colour, marker="o"
            )  # , s=s remove size from scatter
        # make one keypoint black
        if black_point is not None:
            ax.scatter(
                pose[black_point, 0],
                pose[black_point, 1],
                pose[black_point, 2],
                color="black",
                marker="x",
                s=50,
            )

        if connections is None and pose.shape[-2] == 61:
            connections = ALL_EDGES

        # plot connections if not None
        if connections is not None:
            connections_ = (
                connections[p] if isinstance(connections[0][0], tuple) else connections
            )
            for k, (x, y) in enumerate(connections_):
                color = colors_p[k]
                if k == black_edge:
                    color = np.array((1.0, 1.0, 1.0))
                axes_line[p] = ax.plot(
                    [pose[x, 0], pose[y, 0]],
                    [pose[x, 1], pose[y, 1]],
                    zs=[pose[x, 2], pose[y, 2]],
                    linewidth=lw,
                    color=color,
                )[0]
        if number_keypoints:
            for i in range(len(pose)):
                ax.text(pose[i, 0], pose[i, 1], pose[i, 2], str(i), fontsize=12)

    ax.set_xlim(dim_box[0])
    ax.set_ylim(dim_box[1])
    ax.set_zlim(dim_box[2])
    ax.set_box_aspect(
        (
            dim_box[0, 1] - dim_box[0, 0],
            dim_box[1, 1] - dim_box[1, 0],
            dim_box[2, 1] - dim_box[2, 0],
        )
    )
    if title is not None and title != "":
        if is_title_below:
            ax.set_title(title, fontsize=title_fontsize, y=-0.01)
        else:
            ax.set_title(title, fontsize=title_fontsize)
    ax.view_init(azim=azim, elev=elev, roll=roll)
    ax.legend(axes_line, legend, prop={"size": legend_fontsize})
    if is_blank:
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor("w")
        ax.yaxis.pane.set_edgecolor("w")
        ax.zaxis.pane.set_edgecolor("w")
        if show_axes:
            ax.axes.xaxis.set_ticks([])
            ax.axes.yaxis.set_ticks([])
            ax.axes.zaxis.set_ticks([])
        else:
            ax.axis("off")
        ax.grid(False)
    else:
        ax.set_xlabel("x", fontsize=25)
        ax.set_ylabel("y", fontsize=25)
        ax.set_zlabel("z", fontsize=25)
    if save_fname is not None and save_fname != "":
        plt.savefig(
            save_fname, bbox_inches="tight", pad_inches=0, dpi=dpi, transparent=True
        )
        print(f"Plot Saved: {save_fname}")
    # make plot tight
    plt.tight_layout()

    return fig


if __name__ == "__main__":
    print("Done")

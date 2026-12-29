"""Dataset conventions shared by projection, tracking, evaluation and display."""
from dataclasses import dataclass


@dataclass(frozen=True)
class GroundSpec:
    dataset: str
    cameras: int
    frames: range
    shape: tuple  # rows (Y), columns (X), 10 cm per cell
    bounds: tuple  # x_min, x_max, y_min, y_max in centimetres
    annotation_digits: int
    heights: tuple

    @property
    def origin(self):
        return self.bounds[0]+5, self.bounds[2]+5

    def position_cm(self, pid):
        # Both annotation grids use 2.5 cm steps, with X varying fastest.
        h,w = self.shape
        if type(pid) is not int or not 0 <= pid < h*w*16:
            raise ValueError(f"{self.dataset} positionID 无效，收到 {pid!r}")
        row,col = divmod(pid, w*4)
        return self.bounds[0]+2.5*col, self.bounds[2]+2.5*row


WILDTRACK = GroundSpec("Wildtrack", 7, range(0,2000,5), (360,120),
                       (-300,900,-900,2700), 8, (0.,90.,170.))
MULTIVIEWX = GroundSpec("MultiviewX", 6, range(400), (160,250),
                        (0,2500,0,1600), 5, (0.,90.,180.))


def spec_for(dataset):
    if dataset == "MultiviewX":
        return MULTIVIEWX
    if dataset == "Wildtrack":
        return WILDTRACK
    raise ValueError(f"无地面融合配置 {dataset}")

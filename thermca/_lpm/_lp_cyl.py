"""Functionality for cylinder lumped parameter models."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, NamedTuple
from math import tau

from numpy import array, linspace, zeros, ndarray, arange, int64, log, eye, roll
from scipy.sparse import coo_matrix, csr_matrix

from thermca._lpm._cyl import Cylinder, EQUAL_RAD, EQUAL_VOL
from thermca._lpm._lp_link_surf import LPFace


class LPBase(LPFace):
    def center(self):
        return self.body.orient([0.0, 0.0, 0.0])

    def dock_lctn(self):
        return self.body.orient(
            [
                0.0,
                self.body.inner_rad + (self.body.outer_rad - self.body.inner_rad) / 2.0,
                0.0,
            ]
        )

    def dock_dirn(self):
        return self.body.orient([-1.0, 0.0, 0.0])

    def body_marg_node_idxs(self):
        return self.body.node_idxs_2d()[:, 0]

    def node_lctns(self):
        body = self.body
        lctns = zeros((body.rad_div, 3))
        # node_lctns[:, 0] = 0.
        lctns[:, 1] = body.rad_node_lctns()
        # node_lctns[:, 2] = 0.
        return body.orient(lctns)

    def node_areas(self):
        body = self.body
        return tau / 2.0 * (body.rad_borders()[1:] ** 2 - body.rad_borders()[:-1] ** 2)

    def node_geras(self):
        body = self.body
        return body.orient_geras(
            self.node_areas() / (body.axial_node_lctns()[0] - body.axial_borders()[0]),
            None,
            None,
        )


class LPEnd(LPFace):
    def center(self):
        return self.body.orient([self.body.lgth, 0.0, 0.0])

    def dock_lctn(self):
        return self.body.orient(
            [
                self.body.lgth,
                self.body.inner_rad + (self.body.outer_rad - self.body.inner_rad) / 2.0,
                0.0,
            ]
        )

    def dock_dirn(self):
        return self.body.orient([1.0, 0.0, 0.0])

    def body_marg_node_idxs(self):
        return self.body.node_idxs_2d()[:, -1]

    def node_lctns(self):
        body = self.body
        lctns = zeros((body.rad_div, 3))
        lctns[:, 0] = body.axial_borders()[-1]
        lctns[:, 1] = body.rad_node_lctns()
        return body.orient(lctns)

    def node_areas(self):
        return self.body.face.base.node_areas()

    def node_geras(self):
        return self.body.face.base.node_geras()


class LPInner(LPFace):
    def rad(self):
        return self.body.inner_rad

    def dock_lctn(self):
        return self.body.orient([self.body.lgth / 2, self.body.inner_rad, 0.0])

    def dock_dirn(self):
        return self.body.orient([0.0, -1.0, 0.0])

    def body_marg_node_idxs(self):
        return self.body.node_idxs_2d()[0, :]

    def node_lctns(self):
        body = self.body
        lctns = zeros((body.lgth_div, 3))
        lctns[:, 0] = body.axial_node_lctns()
        lctns[:, 1] = body.rad_borders()[0]
        return body.orient(lctns)

    def node_areas(self):
        body = self.body
        return (
            tau
            * body.rad_borders()[0]
            * (body.axial_borders()[1:] - body.axial_borders()[:-1])
        )

    def node_geras(self):
        body = self.body
        return body.orient_geras(
            None,
            (
                tau
                * (body.axial_borders()[1:] - body.axial_borders()[:-1])
                / log(body.rad_node_lctns()[0] / body.rad_borders()[0])
            ),
            None,
        )


class LPOuter(LPFace):
    def rad(self):
        return self.body.outer_rad

    def dock_lctn(self):
        return self.body.orient([self.body.lgth / 2.0, self.body.outer_rad, 0.0])

    def dock_dirn(self):
        return self.body.orient([0.0, 1.0, 0.0])

    def body_marg_node_idxs(self):
        return self.body.node_idxs_2d()[-1, :]

    def node_lctns(self):
        body = self.body
        lctns = zeros((body.lgth_div, 3))
        lctns[:, 0] = body.axial_node_lctns()
        lctns[:, 1] = body.rad_borders()[-1]
        return body.orient(lctns)

    def node_areas(self):
        body = self.body
        return (
            tau
            * body.rad_borders()[-1]
            * (body.axial_borders()[1:] - body.axial_borders()[:-1])
        )

    def node_geras(self):
        body = self.body
        return body.orient_geras(
            None,
            (
                tau
                * (body.axial_borders()[1:] - body.axial_borders()[:-1])
                / log(body.rad_borders()[-1] / body.rad_node_lctns()[-1])
            ),
            None,
        )


class CylFaces(NamedTuple):
    inner: Optional[LPInner]
    outer: LPOuter
    base: LPBase
    end: LPEnd


@dataclass
class LPCyl:
    name: str
    lgth: float
    inner_rad: float
    outer_rad: float
    lgth_div: int
    rad_div: int
    posn: ndarray
    dirn: ndarray
    face: CylFaces = field(init=False)
    rad_div_mode: str

    @classmethod
    def from_cyl(cls, cyl: Cylinder):
        lp_cyl = cls(
            name=cyl.name,
            lgth=cyl.length,
            inner_rad=cyl.inner_radius,
            outer_rad=cyl.outer_radius,
            lgth_div=cyl.length_divisions,
            rad_div=cyl.radial_divisions,
            posn=array(cyl.position),
            dirn=eye(3)['xyz'.index(cyl.axis)],
            rad_div_mode=cyl.radial_division_mode,
        )
        lp_cyl.face = CylFaces(
            inner=(LPInner('inner', lp_cyl) if lp_cyl.inner_rad > 0.0 else None),
            outer=LPOuter('outer', lp_cyl),
            base=LPBase('base', lp_cyl),
            end=LPEnd('end', lp_cyl),
        )
        return lp_cyl

    @property
    def axis_idx(self):
        return int(self.dirn.argmax())

    def orient(self, coordinates):
        # Cyclic permutations preserve handedness. The representative radial
        # direction is Y for X cylinders, Z for Y cylinders and X for Z cylinders.
        return roll(coordinates, self.axis_idx, axis=-1)

    def orient_geras(self, axial, radial, unused):
        # Match the solver's global X, Y, Z conductivity slots to the mesh.
        local = (axial, radial, unused)
        i = self.axis_idx
        return local[-i:] + local[:-i]

    def axial_borders(self):
        """Local x-coordinates of axial sub-cylinder borders"""
        return get_equal_lgth_border_lctns(0.0, self.lgth, self.lgth_div)

    def rad_borders(self):
        if self.rad_div_mode == EQUAL_VOL:
            return get_equal_vol_border_rads(
                self.inner_rad, self.outer_rad, self.rad_div
            )
        elif self.rad_div_mode == EQUAL_RAD:
            return get_equal_lgth_border_lctns(
                self.inner_rad, self.outer_rad, self.rad_div
            )
        else:
            raise ValueError("'rad_div_mode' must be 'EQUAL_RAD' or 'EQUAL_VOL'.")

    def center(self):
        return self.orient(
            [self.lgth / 2, self.inner_rad + (self.outer_rad - self.inner_rad) / 2, 0.0]
        )

    def vol(self):
        return tau / 2.0 * (self.outer_rad**2 - self.inner_rad**2) * self.lgth

    def node_count(self):
        return self.lgth_div * self.rad_div

    # def node_idxs(self):
    #     return arange(self.node_count(), dtype=int64)

    def node_idxs_2d(self):
        # return self.node_idxs().reshape((self.lgth_div, self.rad_div))
        return arange(self.node_count(), dtype=int64).reshape(
            (self.rad_div, self.lgth_div)
        )

    def node_vols(self):
        y_border = self.rad_borders()
        x_border = self.axial_borders()
        base_areas = tau / 2 * (y_border[1:] ** 2 - y_border[:-1] ** 2)
        volus = zeros(self.node_count())
        volus_2d = volus.reshape((self.rad_div, self.lgth_div))
        for rad_idx in range(self.rad_div):
            volus_2d[rad_idx, :] = base_areas[rad_idx] * (x_border[1:] - x_border[:-1])
        return volus

    def node_lctns(self):
        lctns = zeros((self.node_count(), 3))
        lctns_2d = lctns.reshape((self.rad_div, self.lgth_div, 3))
        for rad_idx in range(self.rad_div):
            lctns_2d[rad_idx, :, 0] = self.axial_node_lctns()[:]
            lctns_2d[rad_idx, :, 1] = self.rad_node_lctns()[rad_idx]
            # lctns_2d[di, :, 2] = 0.
        return self.orient(lctns)

    def axial_node_lctns(self):
        return get_equal_lgth_node_lctns(0.0, self.lgth, self.lgth_div)

    def rad_node_lctns(self):
        if self.rad_div_mode == EQUAL_VOL:
            return get_equal_vol_node_rads(self.inner_rad, self.outer_rad, self.rad_div)
        elif self.rad_div_mode == EQUAL_RAD:
            return get_equal_lgth_node_lctns(
                self.inner_rad, self.outer_rad, self.rad_div
            )

    def node_geras(self):
        xdivs, ydivs = self.lgth_div, self.rad_div
        x_node, y_node = self.axial_node_lctns(), self.rad_node_lctns()
        x_border, y_border = self.axial_borders(), self.rad_borders()
        node_count = ydivs * xdivs
        entries_x, entries_y = {}, {}

        def node_index(y, x):
            return y * xdivs + x

        # Local x is axial for every orientation. Keep axial indices contiguous.
        for yi in range(ydivs):
            for xi in range(xdivs - 1):
                entries_x[(node_index(yi, xi), node_index(yi, xi + 1))] = (
                    tau
                    / 2.0
                    * (y_border[yi + 1] ** 2 - y_border[yi] ** 2)
                    / (x_node[xi + 1] - x_node[xi])
                )
        # Local y represents radial conduction through concentric shells.
        for yi in range(ydivs - 1):
            for xi in range(xdivs):
                entries_y[(node_index(yi, xi), node_index(yi + 1, xi))] = (
                    tau
                    * (x_border[xi + 1] - x_border[xi])
                    / log(y_node[yi + 1] / y_node[yi])
                )

        matrices = []
        for entries in (entries_x, entries_y):
            rows, cols, values = [], [], []
            for (i, j), value in entries.items():
                rows.extend((i, j))
                cols.extend((j, i))
                values.extend((value, value))
            matrices.append(
                coo_matrix(
                    (values, (rows, cols)), shape=(node_count, node_count)
                ).tocsr()
            )
        return self.orient_geras(*matrices, csr_matrix((node_count, node_count)))

    def bounding_box(self):
        """The bounding box of the points of the mesh.

        A 2dimensional array where the first row contains the minimum
        values in each dimension and the second row contains the maximum
        values.
        """
        radius = self.outer_rad * (1 - self.dirn)
        return array([self.posn - radius, self.posn + self.lgth * self.dirn + radius])

    def __hash__(self):
        return id(self)


def get_equal_lgth_border_lctns(lctn0, lctn1, num_div):
    """Local coordinates of equal length sub-block borders"""
    return linspace(lctn0, lctn1, num_div + 1)


def get_equal_lgth_node_lctns(lctn0, lctn1, num_div):
    """Local coordinates of equal length sub-block nodes"""
    bl = get_equal_lgth_border_lctns(lctn0, lctn1, num_div)
    dl2 = (bl[1] - bl[0]) / 2
    return linspace(bl[0] + dl2, bl[num_div] - dl2, num_div)


def get_equal_vol_border_rads(inner_rad, outer_rad, num_div):
    """Local coordinates of radial sub-block borders for equal volumes"""
    border_rads = zeros(num_div + 1)
    border_rads[0] = inner_rad  # First border is inner radius
    for i in range(1, num_div, 1):
        pir = border_rads[i - 1]  # Previous inner radius
        ndiv = num_div - i + 1  # Reduce divisions
        border_rads[i] = (ndiv * (ndiv * pir**2 + outer_rad**2 - pir**2)) ** 0.5 / ndiv
    border_rads[num_div] = outer_rad
    return border_rads


def get_equal_vol_node_rads(inner_rad, outer_rad, num_div):
    """Local coordinates of radial sub-block borders for equal volumes"""
    node_rads = get_equal_vol_border_rads(inner_rad, outer_rad, num_div * 2)
    return node_rads[1::2]

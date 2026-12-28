from scipy.sparse import diags
from numpy import ndarray, zeros, add, int64, diff, repeat

from thermca._baseelements import check_capacities
from thermca._lpm._lp_system import LPSystem, series_conductance


class LPIO:
    """Lumped parameter state space IO-system

    Args:
        lp_sys: Lumped parameter system of part
        films: Boundary film coefficients on linked surfaces
        film_surf_idxs: Indices of linked surfaces regarding 'films'
        surf_net_idxs: Network indices of all surfaces of this part
        link_elem_net_idxs: Network indices of element nodes linked to
            the surfaces of this part
        link_self_net_idxs: Network indices of nodes representing the
            linked surfaces of this part by mean surface temperatures
    """

    def __init__(
        self,
        lp_sys: LPSystem,
        films,
        film_surf_idxs,
        surf_net_idxs: ndarray,
        link_elem_net_idxs,
        link_self_net_idxs,
    ):
        self.lp_sys = lp_sys
        self.films = films
        self.film_surf_idxs = film_surf_idxs
        self.surf_net_idxs = surf_net_idxs
        self.link_elem_net_idxs = link_elem_net_idxs
        self.link_self_net_idxs = link_self_net_idxs
        self.L_film_margs = film_marg_series(lp_sys, films, film_surf_idxs)
        self.external_film_idxs = zeros(len(films), dtype=bool)
        self.link_temps = None  # Allocated only for parts coupled to another LP.
        self.material_version = 0
        self._marg_films = films.copy()
        # Consumers can detect changes even across several LP matrix updates.
        self.film_marg_versions = zeros(len(films), dtype=int64)
        self._marg_material_changed = False
        self._marg_surfaces = tuple(
            (lp_sys.surf_face_areas[fi], lp_sys.surf_to_marg_data_idxs[fi],
             lp_sys.marg_dof_idxs[fi])
            for fi in film_surf_idxs
        )
        self.L_film_margs_sum = self.L_film_margs.sum(axis=0)
        A_body, A_film_margs, M_inv = to_state_space(
            lp_sys.M_diag, lp_sys.L[: lp_sys.dof], self.L_film_margs
        )

        # Fast runtime version of: A = A_body + sum(A_film_margs)
        A_body_coo = A_body.tocoo(copy=False)
        A_diag_data_idxs = (A_body_coo.row == A_body_coo.col).nonzero()[0]
        # Vectors of diagonals
        A_film_margs_diag = M_inv.data * self.L_film_margs.sum(axis=1)
        A = A_body.copy()
        A.data[A_diag_data_idxs] += A_film_margs_diag

        self.A_body = A_body
        self.A_diag_data_idxs = A_diag_data_idxs
        self.A = A
        # self.B = B
        self.M_inv = M_inv
        self.C_marg = lp_sys.C_marg
        self.C_body = lp_sys.C_body

    def update_material_properties(self, body_temps):
        """Update temperature dependent material properties"""
        lp_sys = self.lp_sys
        lp_sys.update_material_properties(body_temps)
        check_capacities(lp_sys.M_diag)
        self._marg_material_changed = True
        self.material_version += 1
        self.M_inv.data = 1.0 / lp_sys.M_diag
        # self.B = sparse_diag_dot_dense(self.M_inv.data, fe_sys.Qs)
        self.A_body.data[:] = _scaled_body_data(self.M_inv.data, lp_sys.L[: lp_sys.dof])

    def update_state_matrix(self):
        """Update film-margin conductances and the state matrix."""
        self.update_film_margins()
        return self.assemble_state_matrix()

    def update_film_margins(self):
        """Update the film-margin columns used in the stationary heat balance."""
        # Keep unchanged joint columns. Preserve the dense layout and the
        # original arithmetic/reduction order so solver step selection is stable.
        L_film_margs = self.L_film_margs
        for i, (film, (face_areas, smxdxs, marg_idxs)) in enumerate(
            zip(self.films, self._marg_surfaces)
        ):
            if self.external_film_idxs[i]:
                continue
            if self._marg_material_changed or film != self._marg_films[i]:
                column = L_film_margs[:, i]
                column.fill(0.)
                film_conds = face_areas * film
                marg_conds = -self.lp_sys.L.data[smxdxs]
                add.at(column, marg_idxs, series_conductance(film_conds, marg_conds))
                self._marg_films[i] = film
                self.film_marg_versions[i] += 1
        self._marg_material_changed = False

    def assemble_state_matrix(self):
        """Assemble the state matrix and column sums from current conductances."""
        L_film_margs = self.L_film_margs
        self.L_film_margs_sum = L_film_margs.sum(axis=0)
        A_film_margs_diag = self.M_inv.data * L_film_margs.sum(axis=1)
        self.A.data = self.A_body.data.copy()
        self.A.data[self.A_diag_data_idxs] += A_film_margs_diag
        return self.L_film_margs_sum


def film_marg_series(lp_sys, films, film_idxs):
    """Series connection of margin and film for every surface"""
    L_film_margs = zeros((lp_sys.dof, len(films)))
    for i, (face_areas, film, smxdxs, marg_idxs) in enumerate(
        zip(
            (lp_sys.surf_face_areas[fi] for fi in film_idxs),
            films,
            (lp_sys.surf_to_marg_data_idxs[fi] for fi in film_idxs),
            (lp_sys.marg_dof_idxs[fi] for fi in film_idxs),
        )
    ):
        # Film and margin conductance for each surface face
        film_conds = face_areas * film
        marg_conds = -lp_sys.L.data[smxdxs]
        # Compute series conductance and sum it up for each margin dof
        add.at(
            L_film_margs[:, i],
            marg_idxs,
            series_conductance(film_conds, marg_conds),
        )
    return L_film_margs


def _scaled_body_data(inv_capy, conductance):
    """Scale CSR rows and keep the stored diagonal for adding film terms."""
    return conductance.data * repeat(inv_capy, diff(conductance.indptr))


def to_state_space(M_diag, L_body, L_film_margs):
    """Creates a state space representation

    Args:
        M_diag: Dense vector of the diagonal of capacity matrix
        L_body: Body conductance matrix
        L_film_margs: Series connection of body margin and film
            conductance for every surface

    Returns:
        A_body: State matrix of IO-system containing information of the
            solid state body only
        A_film_marg: State matrices for surf Robin BC containing series
            connection of body margin and film coefficients
        M_inv: Inverse of capacity matrix
    """
    M_inv = diags(1.0 / M_diag, format='csr')

    # A_body = M_inv @ L_body
    A_body = L_body.copy()
    A_body.data = _scaled_body_data(M_inv.data, L_body)
    if len(L_film_margs) > 0:
        A_film_margs = [M_inv @ diags(L, format='csr') for L in L_film_margs.T]
    else:
        A_film_margs = None

    return A_body, A_film_margs, M_inv

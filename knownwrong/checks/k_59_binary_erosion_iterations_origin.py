"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_59_binary_erosion_iterations_origin', 'library': 'scipy', 'function': 'scipy.ndimage.binary_erosion (iterations=2, default brute_force, non-zero origin)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'binary_erosion([[0,1],[1,1]], [[0,1,1]], iterations=2, border_value=1, origin=(0,1)) returns [[0,0],[0,1]]; two erosions applied one after the other give [[0,0],[1,1]].', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #59', 'upstream': ['https://github.com/scipy/scipy/issues/26663'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 3}


def run(emit):
    import numpy as np
    from scipy import ndimage as ndi
    a = [[0, 1], [1, 1]]; fp = [[0, 1, 1]]; origin = (0, 1); border = 1
    cen = (0, 1)   # footprint centre = shape // 2

    def erode_once(g):   # definition: out[x] = AND over footprint cells k of g[x + k - centre - origin]; outside the array = border_value
        R, C = len(g), len(g[0]); out = []
        for i in range(R):
            row = []
            for j in range(C):
                ok = True
                for kj in range(3):
                    if fp[0][kj]:
                        ii = i - cen[0] - origin[0]; jj = j + kj - cen[1] - origin[1]
                        v = g[ii][jj] if 0 <= ii < R and 0 <= jj < C else border
                        ok = ok and bool(v)
                row.append(int(ok))
            out.append(row)
        return out
    right = erode_once(erode_once(a))
    got = ndi.binary_erosion(np.array(a, bool), np.array(fp, bool), iterations=2, border_value=border, origin=origin).astype(int).tolist()
    return dict(present=got != right, library_answer=got, right_answer=right)

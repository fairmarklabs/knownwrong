
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.signal import correlate2d
import shapely
fcluster(Z, 3, criterion='distance')
linkage(y, 'average', optimal_ordering=False)
correlate2d(a, b, mode='valid')
shapely.simplify(g, 0.1, preserve_topology=False)

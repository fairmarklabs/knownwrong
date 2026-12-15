from scipy.sparse import dok_array
D = dok_array((5, 5))
D[[0, 0], [1, 1]] = [1, 2]

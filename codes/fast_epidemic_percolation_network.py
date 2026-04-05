import numpy as np
import networkx as nx
import scipy.sparse
import scipy.sparse.csgraph as csgraph

class EPN:
    def __init__(self, graph, transmission_interval, recovery_interval, nodelist=None):
        '''
        The constructor can take either a networkx graph or a scipy sparse array as input.
        Construction with a scipy sparse array is preferred for large graphs.

        If a scipy sparse array is given, `nodelist` can be provided to specify the node labels 
        in the same order as the rows and columns of the sparse array. 

        If `nodelist` is not provided, the node labels are assumed to be integers from 0 to n-1, 
        where n is the number of nodes. This is the preferred way if you are not interested in 
        the node identity and only care about the network structure.
        '''
        if isinstance(graph, nx.Graph) or isinstance(graph, nx.DiGraph):
            self.nodelist = list(graph.nodes())
            A_graph = nx.to_scipy_sparse_array(graph, nodelist=self.nodelist, format='csr')
        elif scipy.sparse.issparse(graph):
            self.nodelist = nodelist
            A_graph = graph
        else:
            raise ValueError("Input graph must be a networkx graph or a scipy sparse array.")

        error_message = "interval must be a scalar, a list of size equal to the number of edges, " \
                        "or a function that returns a list of size equal to the number of edges."
        
        def intervals_from_arg(arg, size):
            if callable(arg):
                return arg(size)
            elif isinstance(arg, int) or isinstance(arg, float):
                return np.full(size, arg)
            elif isinstance(arg, list) or isinstance(arg, np.ndarray):
                array = np.array(arg)
                if array.ndim != 1 or array.size != size:
                    raise ValueError(error_message)
                return array
            elif isinstance(arg, dict):
                raise NotImplementedError("Dictionary input for interval is not yet implemented.")
            else:
                raise ValueError(error_message)
        
        # Intervals from infection to transmission
        time_to_trans = intervals_from_arg(transmission_interval, A_graph.data.size)
        # Intervals from infection to recovery
        self._time_to_recovery = intervals_from_arg(recovery_interval, A_graph.shape[0])
        
        trans_success = time_to_trans < np.repeat(self._time_to_recovery, np.diff(A_graph.indptr))
        epn_data = np.where(trans_success, time_to_trans, 0)
        # Convert data type to int32 to avoid buffer dtype mismatch error.
        # This may be system-dependent.
        epn_indices = A_graph.indices.astype(np.int32)
        epn_indptr = A_graph.indptr.astype(np.int32)

        # Create a new sparse matrix representing the epidemic percolation network.
        self.adjmat = scipy.sparse.csr_array((epn_data, epn_indices, epn_indptr),
                                             shape=A_graph.shape)
        self.adjmat.eliminate_zeros()
    
    def _bfs(self, source, reverse=False):
        ''' Wrapper for scipy.sparse.csgraph.breadth_first_order.'''
        return csgraph.breadth_first_order(self.adjmat.T if reverse else self.adjmat, source, directed=True, 
                                           return_predecessors=False)
    
    def _calc_lscc(self):
        _, labels = csgraph.connected_components(self.adjmat, directed=True, connection='strong', 
                                                 return_labels=True)
        self._lscc = (labels == np.bincount(labels).argmax()).nonzero()[0]

    def _calc_loutc(self):
        if not hasattr(self, '_lscc'):
            self._calc_lscc()
        self._loutc = self._bfs(self._lscc[0])

    def _calc_linc(self):
        if not hasattr(self, '_lscc'):
            self._calc_lscc()
        self._linc = self._bfs(self._lscc[0], reverse=True)

    def _from_indices(self, indices, *, return_as_indices):
        ''' 
        If return_as_indices is True or self.nodelist is None, return the indices as is.
        Otherwise, return the corresponding node labels.
        '''
        if self.nodelist is None or return_as_indices:
            return indices
        return [self.nodelist[i] for i in indices]
    
    def _to_indices(self, nodes, *, pass_as_indices):
        ''' 
        If pass_as_indices is True or self.nodelist is None, nodes are assumed to be indices.
        Otherwise, convert the node labels to indices.
        '''
        if self.nodelist is None or pass_as_indices:
            return nodes
        return [self.nodelist.index(node) for node in nodes]
    
    def largest_strongly_connected_component(self, return_as_indices=False):
        ''' 
        Return all nodes in the largest strongly connected component.
        If return_as_indices is True, return the nodes expressed as indices of the adjacency matrix.
        Otherwise, return the node labels according to nodelist.
        '''

        if not hasattr(self, '_lscc'):
            self._calc_lscc()
        return self._from_indices(self._lscc, return_as_indices=return_as_indices)
    
    def largest_out_component(self, return_as_indices=False):
        '''
        Return all nodes that can be reached from largest strongly connected component.
        If return_as_indices is True, return the nodes expressed as indices of the adjacency matrix.
        Otherwise, return the node labels according to nodelist.
        '''
        if not hasattr(self, '_loutc'):
            self._calc_loutc()
        return self._from_indices(self._loutc, return_as_indices=return_as_indices)
        
    def largest_in_component(self, return_as_indices=False):
        '''
        Return all nodes that can reach to the largest strongly connected component.
        If return_as_indices is True, return the nodes expressed as indices of the adjacency matrix.
        Otherwise, return the node labels according to nodelist.
        '''
        if not hasattr(self, '_linc'):
            self._calc_linc()
        return self._from_indices(self._linc, return_as_indices=return_as_indices)
    
    def choose_random_seeds_for_large_epidemics(self, rng, *, return_as_indices, num=1, replace=True):
        '''
        Choose random seeds for large epidemics.
        rng is a numpy random number generator.
        If return_as_indices is True, return the nodes expressed as indices of the adjacency matrix.
        Otherwise, return the node labels according to nodelist.
        '''
        linc = self.largest_in_component(return_as_indices=True)
        if len(linc) <= num and not replace:
            seeds = linc
        else:
            seeds = rng.choice(linc, size=num, replace=replace)
        return self._from_indices(seeds, return_as_indices=return_as_indices)
    
    def _dijkstra(self, seed_indices, max_time=None, return_predecessors=False):
        limit = np.inf if max_time is None else max_time
        return csgraph.dijkstra(self.adjmat, indices=seed_indices, limit=limit, directed=True, 
                                return_predecessors=return_predecessors, unweighted=False, min_only=True)

    def numbers_of_secondary_cases(self, seeds, *, pass_as_indices, num_generations=5):
        """Return the number of secondary cases in each of early generations of an outbreak
        starting from seeds."""
        seed_indices = self._to_indices(seeds, pass_as_indices=pass_as_indices)
        inf_times, predecessors, sources = self._dijkstra(
            seed_indices, return_predecessors=True
        )
        if isinstance(seed_indices, (int, np.integer)):
            seed_indices = [seed_indices]
        current_gen = np.array(seed_indices)

        branching_factors_by_generation = []
        for _ in range(num_generations):
            branching_factors = np.sum(predecessors == current_gen[:, None], axis=1)
            branching_factors_by_generation.append(branching_factors)
            current_gen = (predecessors == current_gen[:, None]).nonzero()[1]
            if not current_gen.size:
                break
        return branching_factors_by_generation

    def list_of_secondary_cases(self, seeds, *, pass_as_indices, num_generations=5):
        """Return the number of secondary cases in each of early generations of an outbreak
        starting from seeds."""
        seed_indices = self._to_indices(seeds, pass_as_indices=pass_as_indices)
        inf_times, predecessors, sources = self._dijkstra(
            seed_indices, return_predecessors=True
        )
        if isinstance(seed_indices, (int, np.integer)):
            seed_indices = [seed_indices]
        current_gen = np.array(seed_indices)

        branching_factors_by_generation = [current_gen]
        for _ in range(num_generations):
            current_gen = (predecessors == current_gen[:, None]).nonzero()[1]
            branching_factors_by_generation.append(current_gen)
            if not current_gen.size:
                break
        return branching_factors_by_generation

    def epidemic_dynamics(self, seeds, *, pass_as_indices, return_as_indices,max_time=None, return_recovery=False):
        ''' 
        Return the infection times of nodes in an outbreak starting from seeds infected at time 0. 

        If pass_as_indices is True, seeds are assumed to be indices of the adjacency matrix.
        Otherwise, seeds are assumed to be node labels.

        If return_as_indices is True, return the nodes expressed as indices of the adjacency matrix.
        Otherwise, return the node labels according to nodelist.

        If max_time is not None, the infection time is capped at max_time.
        
        The result is sorted by infection time in ascending order.
        If return_recovery is True, return the recovery times as well, sorted in the same order
        (the order of infection).
        '''
        seed_indices = self._to_indices(seeds, pass_as_indices=pass_as_indices)
        inf_times = self._dijkstra(seed_indices, max_time=max_time, return_predecessors=False)

        # Sort the nodes by infection time and remove nodes that are not infected.
        sorted_indices = np.argsort(inf_times)
        sorted_inf_times = inf_times[sorted_indices]
        sorted_indices = sorted_indices[sorted_inf_times < np.inf]
        sorted_inf_times = sorted_inf_times[sorted_inf_times < np.inf]

        nodes = self._from_indices(sorted_indices, return_as_indices=return_as_indices)
        if return_recovery:
            rec_times = inf_times + self._time_to_recovery
            sorted_rec_times = rec_times[sorted_indices]
            return nodes, sorted_inf_times, sorted_rec_times
        return nodes, sorted_inf_times
    
    def epidemic_outcome(self, seeds, *, pass_as_indices, return_as_indices, max_time=None):
        '''
        Return all nodes that are infected in an outbreak starting from seeds.

        If pass_as_indices is True, seeds are assumed to be indices of the adjacency matrix.
        Otherwise, seeds are assumed to be node labels.

        If return_as_indices is True, return the nodes expressed as indices of the adjacency matrix.
        Otherwise, return the node labels according to nodelist.

        If max_time is not None, the infection time is capped at max_time.
        '''
        seed_indices = self._to_indices(seeds, pass_as_indices=pass_as_indices)

        def get_infected_indices_dijkstra():
            inf_times = self._dijkstra(seed_indices, max_time=max_time, return_predecessors=False)
            return (inf_times < np.inf).nonzero()[0]

        if max_time is None:
            if isinstance(seed_indices, (int, np.integer)):
                inf_indices = self._bfs(seed_indices)
            elif len(seed_indices) < 10:
                inf_indices_list = [self._bfs(seed) for seed in seed_indices]
                inf_indices = np.unique(np.concatenate(inf_indices_list))
            else:
                inf_indices = get_infected_indices_dijkstra()
        else:
            inf_indices = get_infected_indices_dijkstra()
        return self._from_indices(inf_indices, return_as_indices=return_as_indices)

"""Request-local directed geometry and resumable distinct route extraction."""
import heapq
import math
from itertools import count


class CandidateRoadmap:
    def __init__(self, key):
        self.key = key
        self.vertices = {}
        self.edges = {}
        self.adjacency = {}
        self.revision = 0
        self._serial = count()
        self._frontier = []
        self._issued = set()
        self._search_revision = -1
        self._expansion = None
        self.selected_primitives = ()
        self.incomplete = False
        self.max_frontier = 4096
        self._steps = 0

    def add(self, first, last, primitive, cost, *, identity=None):
        cost = float(cost)
        if not math.isfinite(cost) or cost < 0:
            raise ValueError('Route ordering cost must be finite and nonnegative')
        a, b = self.key(first), self.key(last)
        self.vertices[a], self.vertices[b] = first.copy(), last.copy()
        edge = (a, b, identity)
        if edge not in self.edges:
            self.edges[edge] = (primitive, cost)
            self.adjacency.setdefault(a, []).append(edge)
            self.revision += 1

    def advance(self, start, goals):
        """Visit one prefix or expand one outgoing edge of a simple path."""
        start_key = self.key(start)
        goal_keys = {self.key(goal) for goal in goals}
        self._steps += 1
        if self._search_revision != self.revision and (
                not self._frontier and self._expansion is None or self._steps % 32 == 0):
            # Refresh bounded exploration after growth; issued identities survive.
            # Hop count gives new short alternatives service even when an old
            # cheap dense subgraph contains exponentially many simple paths.
            self._frontier = [(0, 0., next(self._serial), (start_key,), ())]
            self._expansion = None
            self._search_revision = self.revision
        if self._expansion is not None:
            cost, vertices, edges, outgoing = self._expansion
            edge = next(outgoing, None)
            if edge is None:
                self._expansion = None
            elif edge[1] not in vertices:
                if len(self._frontier) >= self.max_frontier:
                    self.incomplete = True
                else:
                    priority = 0 if edge[1] in goal_keys else len(edges)+1
                    heapq.heappush(self._frontier, (priority, cost+self.edges[edge][1],
                                                  next(self._serial), vertices+(edge[1],), edges+(edge,)))
            return None
        if not self._frontier:
            return None
        _, cost, _, vertices, edges = heapq.heappop(self._frontier)
        if vertices[-1] in goal_keys:
            if edges not in self._issued:
                self._issued.add(edges)
                self.selected_primitives = tuple(self.edges[edge][0] for edge in edges)
                return [self.vertices[key] for key in vertices]
            return None
        self._expansion = (cost, vertices, edges, iter(self.adjacency.get(vertices[-1], ())))
        return None

    @property
    def exhausted(self):
        return (not self._frontier and self._expansion is None
                and self._search_revision == self.revision)

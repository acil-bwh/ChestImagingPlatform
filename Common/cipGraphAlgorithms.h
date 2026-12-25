/**
 *  \file cipGraphAlgorithms
 *  \ingroup common
 *  \brief Graph algorithms used to impose a topology on particles. They only
 *  need the VTK modules that every VTK build contains.
 */

#ifndef __cipGraphAlgorithms_h
#define __cipGraphAlgorithms_h

#include "vtkSmartPointer.h"

#include <string>

class vtkGraph;
class vtkIntArray;
class vtkMutableUndirectedGraph;

namespace cip {
  /** Compute the minimum spanning tree (or forest, if the graph is not connected)
   *  with Kruskal's algorithm. The weights are read from the edge data array with
   *  the given name. Edges with equal weights are considered in the order in which
   *  they were added to the graph, so that the result is the same on every platform.
   *  The output has all the vertices of the input, also the ones without any edge. */
  vtkSmartPointer< vtkMutableUndirectedGraph > ComputeMinimumSpanningTree( vtkMutableUndirectedGraph* weightedGraph,
                                                                           const std::string& edgeWeightArrayName );

  /** Get the number of the connected component to which each vertex belongs. The
   *  components are numbered from zero, in the order of their first vertex. */
  vtkSmartPointer< vtkIntArray > ComputeConnectedComponents( vtkGraph* graph );
}

#endif

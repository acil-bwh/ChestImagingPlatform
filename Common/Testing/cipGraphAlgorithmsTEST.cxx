#include "cipGraphAlgorithms.h"
#include "cipExceptionObject.h"

#include "vtkDataSetAttributes.h"
#include "vtkDoubleArray.h"
#include "vtkIntArray.h"
#include "vtkMutableUndirectedGraph.h"
#include "vtkSmartPointer.h"

#include <algorithm>
#include <iostream>
#include <set>
#include <utility>

int main( int, char*[] )
{
  // Two groups of connected vertices (0, 1, 3, 4 and 2, 5, 6) and one vertex without edges (7).
  // The edges 0-1, 1-3 and 0-3 have equal weights, so the first two of them must be used.
  const int numberOfVertices = 8;
  const int numberOfEdges    = 8;
  const int edges[numberOfEdges][2]    = { {0, 1}, {1, 3}, {0, 3}, {3, 4}, {0, 4}, {5, 2}, {6, 5}, {2, 6} };
  const double weights[numberOfEdges]  = { 2.0,    2.0,    2.0,    5.0,    4.0,    1.0,    3.0,    0.5 };
  const std::set< std::pair< int, int > > expectedTree = { {0, 1}, {1, 3}, {0, 4}, {2, 5}, {2, 6} };
  const int expectedComponents[numberOfVertices] = { 0, 0, 1, 0, 0, 1, 1, 2 };

  vtkSmartPointer< vtkMutableUndirectedGraph > graph = vtkSmartPointer< vtkMutableUndirectedGraph >::New();
  for ( int i=0; i<numberOfVertices; i++ )
    {
    graph->AddVertex();
    }

  vtkSmartPointer< vtkDoubleArray > weightArray = vtkSmartPointer< vtkDoubleArray >::New();
    weightArray->SetName( "Weights" );
  for ( int i=0; i<numberOfEdges; i++ )
    {
    graph->AddEdge( edges[i][0], edges[i][1] );
    weightArray->InsertNextValue( weights[i] );
    }
  graph->GetEdgeData()->AddArray( weightArray );

  vtkSmartPointer< vtkMutableUndirectedGraph > tree = cip::ComputeMinimumSpanningTree( graph, "Weights" );
  if ( tree == nullptr || tree->GetNumberOfVertices() != numberOfVertices )
    {
    std::cerr << "FAILED: The tree does not have the vertices of the graph" << std::endl;
    return 1;
    }

  std::set< std::pair< int, int > > treeEdges;
  for ( vtkIdType i=0; i<tree->GetNumberOfEdges(); i++ )
    {
    // The edges have no direction, so sort their vertices
    const int source = static_cast< int >( tree->GetSourceVertex( i ) );
    const int target = static_cast< int >( tree->GetTargetVertex( i ) );
    treeEdges.insert( std::make_pair( std::min( source, target ), std::max( source, target ) ) );
    }
  if ( tree->GetNumberOfEdges() != static_cast< vtkIdType >( expectedTree.size() ) || treeEdges != expectedTree )
    {
    std::cerr << "FAILED: Wrong edges in the minimum spanning tree" << std::endl;
    return 1;
    }

  // The components of the tree are the ones of the graph
  vtkGraph* graphs[2] = { graph, tree };
  for ( int g=0; g<2; g++ )
    {
    vtkSmartPointer< vtkIntArray > components = cip::ComputeConnectedComponents( graphs[g] );
    for ( int i=0; i<numberOfVertices; i++ )
      {
      if ( components->GetValue( i ) != expectedComponents[i] )
        {
        std::cerr << "FAILED: Wrong connected component for vertex " << i << std::endl;
        return 1;
        }
      }
    }

  try
    {
    cip::ComputeMinimumSpanningTree( graph, "NoSuchArray" );
    std::cerr << "FAILED: Missing weights were accepted" << std::endl;
    return 1;
    }
  catch ( cip::ExceptionObject& )
    {
    }

  std::cout << "PASSED" << std::endl;
  return 0;
}

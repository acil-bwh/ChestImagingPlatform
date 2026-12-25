/**
 *  \file cipGraphAlgorithms
 *  \ingroup common
 */

#include "cipGraphAlgorithms.h"
#include "cipExceptionObject.h"

#include "vtkDataArray.h"
#include "vtkDataSetAttributes.h"
#include "vtkExtractSelectedGraph.h"
#include "vtkIdTypeArray.h"
#include "vtkIntArray.h"
#include "vtkMutableUndirectedGraph.h"
#include "vtkSelection.h"
#include "vtkSelectionNode.h"

#include <algorithm>
#include <numeric>
#include <vector>

namespace
{
  // Sets of connected vertices. Each set is identified by one of its vertices.
  class DisjointSets
  {
  public:
    explicit DisjointSets( vtkIdType numberOfVertices ) : Parents( numberOfVertices )
    {
      std::iota( this->Parents.begin(), this->Parents.end(), 0 );
    }

    vtkIdType Find( vtkIdType vertex )
    {
      while ( this->Parents[vertex] != vertex )
        {
        this->Parents[vertex] = this->Parents[this->Parents[vertex]];
        vertex = this->Parents[vertex];
        }

      return vertex;
    }

    // Returns false if the two vertices were already in the same set
    bool Join( vtkIdType vertex1, vtkIdType vertex2 )
    {
      vertex1 = this->Find( vertex1 );
      vertex2 = this->Find( vertex2 );
      this->Parents[std::max( vertex1, vertex2 )] = std::min( vertex1, vertex2 );

      return vertex1 != vertex2;
    }

  private:
    std::vector< vtkIdType > Parents;
  };
}

vtkSmartPointer< vtkMutableUndirectedGraph > cip::ComputeMinimumSpanningTree( vtkMutableUndirectedGraph* weightedGraph,
                                                                              const std::string& edgeWeightArrayName )
{
  const vtkIdType numberOfEdges = weightedGraph->GetNumberOfEdges();

  vtkDataArray* weights = weightedGraph->GetEdgeData()->GetArray( edgeWeightArrayName.c_str() );
  if ( weights == nullptr || weights->GetNumberOfTuples() != numberOfEdges )
    {
    throw cip::ExceptionObject( __FILE__, __LINE__, "cip::ComputeMinimumSpanningTree",
                                "The graph does not have one weight per edge" );
    }

  std::vector< vtkIdType > edgeIDs( numberOfEdges );
  std::iota( edgeIDs.begin(), edgeIDs.end(), 0 );
  std::stable_sort( edgeIDs.begin(), edgeIDs.end(), [weights]( vtkIdType edge1, vtkIdType edge2 )
    {
    return weights->GetTuple1( edge1 ) < weights->GetTuple1( edge2 );
    } );

  DisjointSets sets( weightedGraph->GetNumberOfVertices() );
  vtkSmartPointer< vtkIdTypeArray > treeEdgeIDs = vtkSmartPointer< vtkIdTypeArray >::New();
  for ( vtkIdType edgeID : edgeIDs )
    {
    if ( sets.Join( weightedGraph->GetSourceVertex( edgeID ), weightedGraph->GetTargetVertex( edgeID ) ) )
      {
      treeEdgeIDs->InsertNextValue( edgeID );
      }
    }

  vtkSmartPointer< vtkSelectionNode > selectionNode = vtkSmartPointer< vtkSelectionNode >::New();
    selectionNode->SetSelectionList( treeEdgeIDs );
    selectionNode->SetContentType( vtkSelectionNode::INDICES );
    selectionNode->SetFieldType( vtkSelectionNode::EDGE );

  vtkSmartPointer< vtkSelection > selection = vtkSmartPointer< vtkSelection >::New();
    selection->AddNode( selectionNode );

  vtkSmartPointer< vtkExtractSelectedGraph > extractSelection = vtkSmartPointer< vtkExtractSelectedGraph >::New();
    extractSelection->SetInputData( 0, weightedGraph );
    extractSelection->SetInputData( 1, selection );
    extractSelection->Update();

  return vtkMutableUndirectedGraph::SafeDownCast( extractSelection->GetOutput() );
}

vtkSmartPointer< vtkIntArray > cip::ComputeConnectedComponents( vtkGraph* graph )
{
  const vtkIdType numberOfVertices = graph->GetNumberOfVertices();

  DisjointSets sets( numberOfVertices );
  for ( vtkIdType edgeID = 0; edgeID < graph->GetNumberOfEdges(); edgeID++ )
    {
    sets.Join( graph->GetSourceVertex( edgeID ), graph->GetTargetVertex( edgeID ) );
    }

  vtkSmartPointer< vtkIntArray > components = vtkSmartPointer< vtkIntArray >::New();
    components->SetName( "component" );
    components->SetNumberOfValues( numberOfVertices );

  // A set is identified by its lowest vertex, so that vertex has always been numbered already
  int numberOfComponents = 0;
  for ( vtkIdType vertex = 0; vertex < numberOfVertices; vertex++ )
    {
    const vtkIdType first = sets.Find( vertex );
    components->SetValue( vertex, first == vertex ? numberOfComponents++ : components->GetValue( first ) );
    }

  return components;
}

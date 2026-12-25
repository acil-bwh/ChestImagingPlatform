/** \file
 *  \ingroup commandLineTools 
 *  \details This program accepts as input a VTK polydata file
 *  corresponding to airway particles data and produces a VTK polydata
 *  file containing filtered particles labeled by generation.
 * 
 * Impose topology / treating each particle as a graph node, first
 * determine connections between nodes, then determine direction of
 * flow. Graph is assumed to be acyclic, but we do not assume that it
 * is connected. The framework allows for disconnected subgraphs to
 * exist (providing for the case in which we see airway obstruction,
 * due to mucous plugs, e.g., that 
 *
 * This program accepts as input a VTK polydata file corresponding to
 * airway particles data and produces a VTK polydata file containing
 * filtered particles labeled by generation. The input particles are
 * first processed by imposing a topology on the particles point
 * set. This topology is represented by a graph bidirectional edges
 * are formed between a pair of particles provided the pair are both
 * spatially close to one another and sufficiently aligned, where
 * alignment is defined according to the vector connecting the two
 * particles and the angles formed between that vector and the
 * particles' minor eigenvectors. (The user can specify the spatial
 * distance threshold using the -pdt flag and the angle threshold
 * using the -pat flag). Both the distance and angle thresholds are
 * learned from training data. 
 *
 * Training data / kernel density estimation / HMM\n";
 *
 *
 *
 *  Usage: FilterAndLabelAirwayParticlesByGeneration \<options\> where \<options\> is one or more of the following:\n
 *    \<-h\>     Display (this) usage information\n
 *    \<-i\>     Input airway particles file name\n
 *    \<-o\>     Output airway particles file name\n
 */


#ifndef DOXYGEN_SHOULD_SKIP_THIS

#include "vtkSmartPointer.h"
#include "vtkPolyDataReader.h"
#include "vtkPolyDataWriter.h"
#include "vtkCIPAirwayParticlesToGenerationLabeledAirwayParticlesFilter.h"
#include "cipChestConventions.h"
#include "cipHelper.h"
#include "vtkPointData.h"
#include "vtkFloatArray.h"
#include <cfloat>
#include <math.h>
#include <fstream>
#include "LabelAirwayParticlesByGenerationCLP.h"

vtkSmartPointer< vtkPolyData > ReadParticles( const std::string& );
void SetChestTypes( vtkSmartPointer< vtkPolyData >, vtkDataArray* );
void PrintResults( vtkSmartPointer< vtkPolyData >, vtkSmartPointer< vtkPolyData > );

int main( int argc, char *argv[] )
{
  PARSE_ARGS;

  if ( airwayGenerationLabeledAtlasFileNames.empty() )
    {
    std::cerr << "At least one airway generation labeled atlas is needed" << std::endl;
    return cip::ARGUMENTPARSINGERROR;
    }

  // Read the particles to which generation labels are to be assigned
  std::cout << "Reading airway particles..." << std::endl;
  vtkSmartPointer< vtkPolyData > particles = ReadParticles( inParticlesFileName );
  if ( !particles )
    {
    return cip::EXITFAILURE;
    }

  vtkSmartPointer< vtkCIPAirwayParticlesToGenerationLabeledAirwayParticlesFilter > particlesToGenLabeledParticles = 
    vtkSmartPointer< vtkCIPAirwayParticlesToGenerationLabeledAirwayParticlesFilter >::New();
    particlesToGenLabeledParticles->SetInputData( particles );
    particlesToGenLabeledParticles->SetParticleDistanceThreshold( particleDistanceThreshold );
    particlesToGenLabeledParticles->SetKernelDensityEstimationROIRadius( kernelDensityEstimationROIRadius );
    if ( kdeMode )
      {
      particlesToGenLabeledParticles->SetModeToKDE();
      }
    if ( particleRoot >= 0 )
      {
      particlesToGenLabeledParticles->SetParticleRootNodeID( particleRoot );
      }

  for ( unsigned int i=0; i<airwayGenerationLabeledAtlasFileNames.size(); i++ )
    {
    std::cout << "Reading atlas..." << std::endl;
    vtkSmartPointer< vtkPolyData > atlas = ReadParticles( airwayGenerationLabeledAtlasFileNames[i] );
    if ( !atlas )
      {
      return cip::ATLASREADFAILURE;
      }

    particlesToGenLabeledParticles->AddAirwayGenerationLabeledAtlas( atlas );
    }
  particlesToGenLabeledParticles->Update();

  // Optionally print results
  if ( printResults )
    {
    PrintResults( particles, particlesToGenLabeledParticles->GetOutput() );
    }

  // Write the input particles with the new labels, so that the cells and the field data are kept
  SetChestTypes( particles, particlesToGenLabeledParticles->GetOutput()->GetPointData()->GetArray( "ChestType" ) );

  std::cout << "Writing generation-labeled airway particles..." << std::endl;
  vtkSmartPointer< vtkPolyDataWriter > particlesWriter = vtkSmartPointer< vtkPolyDataWriter >::New();
    particlesWriter->SetFileName( outParticlesFileName.c_str() );
    particlesWriter->SetInputData( particles );
  if ( !particlesWriter->Write() )
    {
    std::cerr << "Could not write " << outParticlesFileName << std::endl;
    return cip::EXITFAILURE;
    }

  std::cout << "DONE." << std::endl;

  return cip::EXITSUCCESS;
}

// Read particles and make sure that they have the arrays that the labeling needs. Returns a null
// pointer if that is not possible. Particles files have the chest type either in the
// 'ChestRegionChestType' array or, in older files, in the 'ChestType' array. The returned
// particles have both.
vtkSmartPointer< vtkPolyData > ReadParticles( const std::string& fileName )
{
  vtkSmartPointer< vtkPolyDataReader > reader = vtkSmartPointer< vtkPolyDataReader >::New();
    reader->SetFileName( fileName.c_str() );
    reader->Update();

  vtkSmartPointer< vtkPolyData > particles = reader->GetOutput();
  if ( particles->GetNumberOfPoints() == 0 )
    {
    std::cerr << "Could not read particles from " << fileName << std::endl;
    return nullptr;
    }
  if ( !particles->GetPointData()->GetArray( "scale" ) || !particles->GetPointData()->GetArray( "hevec2" ) )
    {
    std::cerr << "The arrays scale and hevec2 are needed, but they are not both in " << fileName << std::endl;
    return nullptr;
    }

  cip::AssertChestRegionChestTypeArrayExistence( particles );

  cip::ChestConventions conventions;
  vtkDataArray* regionTypes = particles->GetPointData()->GetArray( "ChestRegionChestType" );

  vtkSmartPointer< vtkFloatArray > types = vtkSmartPointer< vtkFloatArray >::New();
    types->SetName( "ChestType" );
    types->SetNumberOfTuples( particles->GetNumberOfPoints() );
  for ( vtkIdType i=0; i<particles->GetNumberOfPoints(); i++ )
    {
    types->SetValue( i, conventions.GetChestTypeFromValue( (unsigned short)( regionTypes->GetTuple1( i ) ) ) );
    }
  particles->GetPointData()->AddArray( types );

  return particles;
}

// Set the chest type of each particle, both in the 'ChestType' and in the 'ChestRegionChestType'
// array. The chest region does not change.
void SetChestTypes( vtkSmartPointer< vtkPolyData > particles, vtkDataArray* types )
{
  cip::ChestConventions conventions;
  vtkDataArray* regionTypes = particles->GetPointData()->GetArray( "ChestRegionChestType" );

  for ( vtkIdType i=0; i<particles->GetNumberOfPoints(); i++ )
    {
    const unsigned char region = conventions.GetChestRegionFromValue( (unsigned short)( regionTypes->GetTuple1( i ) ) );
    const unsigned char type   = (unsigned char)( types->GetTuple1( i ) );
    regionTypes->SetTuple1( i, conventions.GetValueFromChestRegionAndType( region, type ) );
    }

  particles->GetPointData()->AddArray( types );
}

void PrintResults( vtkSmartPointer< vtkPolyData > testParticles, vtkSmartPointer< vtkPolyData > refParticles )
{
  std::vector< unsigned char > statesVec;
  statesVec.push_back( (unsigned char)( cip::TRACHEA ) );
  statesVec.push_back( (unsigned char)( cip::MAINBRONCHUS ) );
  statesVec.push_back( (unsigned char)( cip::UPPERLOBEBRONCHUS ) );
  statesVec.push_back( (unsigned char)( cip::SUPERIORDIVISIONBRONCHUS ) );
  statesVec.push_back( (unsigned char)( cip::LINGULARBRONCHUS ) );
  statesVec.push_back( (unsigned char)( cip::MIDDLELOBEBRONCHUS ) );
  statesVec.push_back( (unsigned char)( cip::INTERMEDIATEBRONCHUS ) );
  statesVec.push_back( (unsigned char)( cip::LOWERLOBEBRONCHUS ) );
  statesVec.push_back( (unsigned char)( cip::AIRWAYGENERATION3 ) );
  statesVec.push_back( (unsigned char)( cip::AIRWAYGENERATION4 ) );
  statesVec.push_back( (unsigned char)( cip::AIRWAYGENERATION5 ) );

  // Create a confusion matrix
  std::vector< std::vector< unsigned int > > confusionMatrix;      
  for ( unsigned int i=0; i<statesVec.size(); i++ )
    {
      std::vector< unsigned int > tmp;
      for ( unsigned int j=0; j<statesVec.size(); j++ )
	{
	  tmp.push_back( 0 );
	}
      confusionMatrix.push_back(tmp);
    }
      
  std::map< unsigned char, unsigned int > intersectionCounter;
  std::map< unsigned char, unsigned int > inTypeCounter;
  std::map< unsigned char, unsigned int > outTypeCounter;
      
  for ( unsigned int i=0; i<statesVec.size(); i++ )
    {
      intersectionCounter[statesVec[i]] = 0;
      inTypeCounter[statesVec[i]]       = 0;
      outTypeCounter[statesVec[i]]      = 0;
    }

  unsigned int trueStateIndex  = 0;
  unsigned int guessStateIndex = 0;
  unsigned char inType, outType;
  for ( unsigned int p=0; p<refParticles->GetNumberOfPoints(); p++ )
    {
      inType  = (unsigned char)( refParticles->GetPointData()->GetArray( "ChestType" )->GetTuple(p)[0] );
      outType = (unsigned char)( testParticles->GetPointData()->GetArray( "ChestType" )->GetTuple(p)[0] );

      for ( unsigned int i=0; i<statesVec.size(); i++ )
	{	      
	  if ( int(statesVec[i]) == int(inType) )
	    {
	      trueStateIndex = i;
	    }
	  if ( int(statesVec[i]) == int(outType) )
	    {
	      guessStateIndex = i;
	    }
	}
      confusionMatrix[trueStateIndex][guessStateIndex] += 1;
      
      if ( inType == outType )
	{
	  intersectionCounter[inType]++;
	}
      inTypeCounter[inType]++;
      outTypeCounter[outType]++;
    }
  
  cip::ChestConventions conventions;
  for ( unsigned int i=0; i<statesVec.size(); i++ )
    {
      double num    = static_cast< float >( intersectionCounter[statesVec[i]] );
      double denom1 = static_cast< float >( inTypeCounter[statesVec[i]] );
      double denom2 = static_cast< float >( outTypeCounter[statesVec[i]] );
      double denom  = denom1 + denom2;
      
      if ( denom > 0.0 )
	{
	  std::cout << "Dice for " << conventions.GetChestTypeName( statesVec[i] ) << ":\t" << 2.0*num/(denom ) << std::endl;
	}
    }
  
  std::cout << "----------------- Confusion Matrix -----------------------" << std::endl;
  for ( unsigned int i=0; i<statesVec.size(); i++ )
    {
      for ( unsigned int j=0; j<statesVec.size(); j++ )
	{
	  std::cout << confusionMatrix[i][j] << "\t";
	}
      std::cout << std::endl;
    }
}

#endif

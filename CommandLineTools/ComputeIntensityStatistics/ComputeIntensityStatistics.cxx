/** \file
 *  \ingroup commandLineTools 
 *  \details This program is used to compute intensity statistics for
 *  chest-region  chest-type pairs. For every pair present in the
 *  input label map, the mean, min, max, median, and standard
 *  deviation are computed. The results are printed to the command
 *  line. 
 *
 *  USAGE: 
 * 
 *  ComputeIntensityStatistics  -c <string> -l <string> 
 *    [--] [--version] [-h]
 * 
 *  Where: 
 * 
 *  -c <string>,  --ctFileName <string>
 *    (required)  Input CT file name
 * 
 *  -l <string>,  --labelMapFileName <string>
 *    (required)  Input label map file name
 * 
 *  --,  --ignore_rest
 *    Ignores the rest of the labeled arguments following this flag.
 * 
 *  --version
 *    Displays version information and exits.
 * 
 *  -h,  --help
 *    Displays usage information and exits.
 *
 *  $Date: 2012-11-05 16:49:21 -0500 (Mon, 05 Nov 2012) $
 *  $Revision: 311 $
 *  $Author: jross $
 *
 */

#ifndef DOXYGEN_SHOULD_SKIP_THIS

#include "ComputeIntensityStatisticsCLP.h"
#include "cipChestConventions.h"
#include "cipHelper.h"
#include "itkImage.h"
#include "itkImageFileReader.h"
#include "itkImageRegionIterator.h"
#include <iostream>
#include <fstream>
#include <limits.h>
#include <map>
#include <vector>

namespace
{

   typedef itk::ImageRegionIterator< cip::LabelMapType > LabelMapIteratorType;
   typedef itk::ImageRegionIterator< cip::CTType >       CTIteratorType;

   struct STATS
   {
     double mean;
     double median;
     double std;
     short  min;
     short  max;
     // Number of voxels with each intensity, from the lowest one to the highest one
     std::vector< unsigned long long > histogram;
   };

}
int main( int argc, char *argv[] )
{
  PARSE_ARGS;

  //
  // Read the label map
  //
  std::cout << "Reading label map..." << std::endl;
  cip::LabelMapReaderType::Pointer labelMapReader = cip::LabelMapReaderType::New();
    labelMapReader->SetFileName( labelMapFileName );
  try
    {
    labelMapReader->Update();
    }
  catch ( itk::ExceptionObject &excp )
    {
    std::cerr << "Exception caught reading label map:";
    std::cerr << excp << std::endl;

    return cip::LABELMAPREADFAILURE;
    }

  //
  // Read the CT image
  //
  std::cout << "Reading CT..." << std::endl;
  cip::CTReaderType::Pointer ctReader = cip::CTReaderType::New();
    ctReader->SetFileName( ctFileName );
  try
    {
    ctReader->Update();
    }
  catch ( itk::ExceptionObject &excp )
    {
    std::cerr << "Exception caught reading CT:";
    std::cerr << excp << std::endl;

    return cip::NRRDREADFAILURE;
    }

  LabelMapIteratorType lIt( labelMapReader->GetOutput(), labelMapReader->GetOutput()->GetBufferedRegion() );

  //
  // Collect the CT values for each region-type pair for
  // subsequent stats computation
  //
  std::map< unsigned short, STATS > labelToStatsMap;

  CTIteratorType cIt( ctReader->GetOutput(), ctReader->GetOutput()->GetBufferedRegion() );

  lIt.GoToBegin();
  while ( !cIt.IsAtEnd() )
    {
    if ( lIt.Get() != 0 )
      {
      std::vector< unsigned long long > & histogram = labelToStatsMap[lIt.Get()].histogram;
      if ( histogram.empty() )
        {
        histogram.resize( SHRT_MAX - SHRT_MIN + 1, 0 );
        }
      histogram[cIt.Get() - SHRT_MIN]++;
      }

    ++lIt;
    ++cIt;
    }

  //
  // Now compute the stats for each label
  //
  std::cout << "Computing statistics..." << std::endl;
  
  //
  // Compute the stats for each label
  // 
  std::map< unsigned short, STATS >::iterator mapIt = labelToStatsMap.begin();

  while ( mapIt != labelToStatsMap.end() )
    {
    const std::vector< unsigned long long > & histogram = mapIt->second.histogram;

    unsigned long long numberOfVoxels = 0;
    double meanAccum = 0.0;
    mapIt->second.min = SHRT_MAX;
    mapIt->second.max = SHRT_MIN;
    for ( unsigned int i=0; i<histogram.size(); i++ )
      {
      if ( histogram[i] > 0 )
        {
        const int hu = static_cast< int >( i ) + SHRT_MIN;
        if ( numberOfVoxels == 0 )
          {
          mapIt->second.min = hu;
          }
        mapIt->second.max = hu;
        numberOfVoxels += histogram[i];
        meanAccum += static_cast< double >( hu )*static_cast< double >( histogram[i] );
        }
      }
    mapIt->second.mean = meanAccum/static_cast< double >( numberOfVoxels );

    //
    // The median is the value at the position numberOfVoxels/2 of the
    // sorted intensities
    //
    double stdAccum = 0.0;
    unsigned long long counter = 0;
    for ( unsigned int i=0; i<histogram.size(); i++ )
      {
      if ( histogram[i] > 0 )
        {
        const int hu = static_cast< int >( i ) + SHRT_MIN;
        if ( counter <= numberOfVoxels/2 )
          {
          mapIt->second.median = hu;
          }
        counter += histogram[i];
        stdAccum += pow( hu - mapIt->second.mean, 2.0 )*static_cast< double >( histogram[i] );
        }
      }
    mapIt->second.std = sqrt( stdAccum/static_cast< double >( numberOfVoxels ) );

    ++mapIt;
    }

  //
  // Now print the results
  //
  cip::ChestConventions conventions;

  mapIt = labelToStatsMap.begin();
  while ( mapIt != labelToStatsMap.end() )
    {
    std::cout << conventions.GetChestRegionNameFromValue( mapIt->first ) << "\t";
    std::cout << conventions.GetChestTypeNameFromValue( mapIt->first ) << ":" << std::endl;
    std::cout << "Mean:\t"   << mapIt->second.mean   << std::endl;
    std::cout << "STD:\t"    << mapIt->second.std    << std::endl;
    std::cout << "Min:\t"    << mapIt->second.min    << std::endl;
    std::cout << "Max:\t"    << mapIt->second.max    << std::endl;
    std::cout << "Median:\t" << mapIt->second.median << std::endl;

    ++mapIt;
    }

  // Print the results to file if the user has specified an output
  // file name
  if (outFileName.compare("NA") != 0)
    {
    std::cout << "Writing results to file..." << std::endl;
    
    std::ofstream file(outFileName.c_str());
        
    // Title
    file<<"File,Region,Type,Mean,STD,Min,Max,Median"<<std::endl;

    // First write the name of label map
    //file << labelMapFileName << ",";

    // First write the header
    mapIt = labelToStatsMap.begin();
    while ( mapIt != labelToStatsMap.end() )
      {
	file << labelMapFileName << ",";
      std::string regionName = conventions.GetChestRegionNameFromValue( mapIt->first );
      std::string typeName   = conventions.GetChestTypeNameFromValue( mapIt->first );
      file << regionName << "," << typeName << "," << mapIt->second.mean << ",";
      file << mapIt->second.std <<",";
      file << mapIt->second.min <<",";
      file << mapIt->second.max <<",";
      file << mapIt->second.median << std::endl;
      ++mapIt;
      }
    
    file.close();
    }

  std::cout << "DONE." << std::endl;

  return cip::EXITSUCCESS;
}

#endif

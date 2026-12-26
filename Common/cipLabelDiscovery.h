/**
 *  \file
 *  \ingroup common
 *  \details Functions to find the values that are present in a label map, and where they are.
 */

#ifndef __cipLabelDiscovery_h
#define __cipLabelDiscovery_h

#include "itkImageRegionConstIterator.h"
#include "itkImageRegionConstIteratorWithIndex.h"

#include <algorithm>
#include <limits>
#include <type_traits>
#include <vector>

namespace cip
{
/** Get the values other than 0 of a label map, in ascending order. Only one table with an
 *  entry for each possible value is needed, no matter how many voxels the image has. */
template < class TLabelMap >
std::vector< typename TLabelMap::PixelType > GetLabels( const TLabelMap* labelMap )
{
  typedef typename TLabelMap::PixelType LabelType;
  static_assert( std::is_unsigned< LabelType >::value && sizeof( LabelType ) <= 2,
                 "The table needs unsigned values with 16 bits at most" );

  const unsigned int numberOfValues = std::numeric_limits< LabelType >::max() + 1u;
  std::vector< char > isPresent( numberOfValues, 0 );

  itk::ImageRegionConstIterator< TLabelMap > it( labelMap, labelMap->GetBufferedRegion() );
  for ( it.GoToBegin(); !it.IsAtEnd(); ++it )
    {
    isPresent[it.Get()] = 1;
    }

  std::vector< LabelType > labels;
  for ( unsigned int value = 1; value < numberOfValues; value++ )
    {
    if ( isPresent[value] )
      {
      labels.push_back( static_cast< LabelType >( value ) );
      }
    }

  return labels;
}

/** Get the smallest region with all the voxels of a label, enlarged in each direction by a
 *  number of voxels but inside of the image. The region is empty if the label isn't present.
 *  A filter that only changes voxels near a structure is much faster in this region. */
template < class TLabelMap >
typename TLabelMap::RegionType GetRegionOfLabel( const TLabelMap* labelMap,
                                                 typename TLabelMap::PixelType label,
                                                 const typename TLabelMap::SizeType& margin )
{
  typename TLabelMap::RegionType region = labelMap->GetBufferedRegion();
  typename TLabelMap::IndexType  lower  = region.GetUpperIndex();
  typename TLabelMap::IndexType  upper  = region.GetIndex();
  bool isPresent = false;

  itk::ImageRegionConstIteratorWithIndex< TLabelMap > it( labelMap, region );
  for ( it.GoToBegin(); !it.IsAtEnd(); ++it )
    {
    if ( it.Get() == label )
      {
      isPresent = true;
      for ( unsigned int d = 0; d < TLabelMap::ImageDimension; d++ )
        {
        lower[d] = std::min( lower[d], it.GetIndex()[d] );
        upper[d] = std::max( upper[d], it.GetIndex()[d] );
        }
      }
    }

  if ( !isPresent )
    {
    return typename TLabelMap::RegionType();
    }

  typename TLabelMap::RegionType regionOfLabel;
    regionOfLabel.SetIndex( lower );
    regionOfLabel.SetUpperIndex( upper );
    regionOfLabel.PadByRadius( margin );
    regionOfLabel.Crop( region );

  return regionOfLabel;
}
}

#endif

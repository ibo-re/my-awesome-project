# /agents/imaging/visualization.py

import numpy as np
import logging
from typing import Dict, Optional, Union, List, Tuple
import matplotlib.pyplot as plt
from io import BytesIO
import base64

logger = logging.getLogger(__name__)
def plot_attention(attention_maps):
    """Generate clinical reports with attention heatmaps"""
    # Create time-series plots showing seizure focus probabilities
class Visualization3D:
    """
    Generates 3D visualizations of brain structures from segmented MRI data.
    """
    
    def __init__(self, config=None):
        """
        Initialize the 3D visualization module.
        
        Args:
            config: Configuration parameters for visualization
        """
        self.config = config or {}
        self.color_map = {
            'cortex': (0.8, 0.2, 0.2, 0.5),        # Red, semi-transparent
            'white_matter': (0.9, 0.9, 0.9, 0.7),  # White, mostly opaque
            'ventricles': (0.1, 0.4, 0.8, 0.6),    # Blue, semi-transparent
            'hippocampus': (0.2, 0.8, 0.2, 0.8),   # Green, mostly opaque
            'tumor': (0.9, 0.2, 0.9, 0.9),         # Magenta, opaque
            'default': (0.5, 0.5, 0.5, 0.5)        # Grey, semi-transparent
        }
        logger.info("3D Visualization module initialized")
    
    def generate(self, 
                mri_data: np.ndarray, 
                segmentation: Dict[str, np.ndarray],
                type: str = '3d_render',
                regions: Optional[List[str]] = None,
                slice_indices: Optional[Tuple[int, int, int]] = None) -> Dict:
        """
        Generate visualization of MRI data with segmentation overlays.
        
        Args:
            mri_data: 3D numpy array containing the MRI scan
            segmentation: Dictionary mapping region names to binary masks
            type: Type of visualization to generate ('3d_render', 'slices', 'surface')
            regions: List of regions to include in visualization (default: all)
            slice_indices: Indices for axial, coronal, and sagittal slices
            
        Returns:
            Dictionary containing visualization data:
                - 'format': str, format of the visualization (e.g., 'png', 'html')
                - 'data': The visualization data (varies by format)
                - 'metadata': Additional information about the visualization
        """
        if regions is None:
            regions = list(segmentation.keys())
        
        # Generate the requested visualization type
        if type == '3d_render':
            return self._generate_3d_render(mri_data, segmentation, regions)
        elif type == 'slices':
            return self._generate_slice_view(mri_data, segmentation, regions, slice_indices)
        elif type == 'surface':
            return self._generate_surface_render(segmentation, regions)
        else:
            logger.warning(f"Unknown visualization type: {type}, falling back to slice view")
            return self._generate_slice_view(mri_data, segmentation, regions, slice_indices)
    
    def _generate_3d_render(self, 
                           mri_data: np.ndarray, 
                           segmentation: Dict[str, np.ndarray],
                           regions: List[str]) -> Dict:
        """
        Generate a 3D volume rendering of the MRI data with segmentation overlays.
        
        Args:
            mri_data: 3D numpy array containing the MRI scan
            segmentation: Dictionary mapping region names to binary masks
            regions: List of regions to include in visualization
            
        Returns:
            Dictionary containing the 3D visualization data
        """
        try:
            # In a real implementation, you would use VTK, Mayavi, or other 3D rendering libraries
            # For demonstration, we'll create a simplified 3D representation using Matplotlib
            
            # Create a figure with 3D axes
            fig = plt.figure(figsize=(10, 10))
            ax = fig.add_subplot(111, projection='3d')
            
            # Get dimensions of the data
            h, w, d = mri_data.shape
            
            # Sample points for volume rendering (downsample for performance)
            sample_rate = 5  # Sample every 5th voxel
            x, y, z = np.meshgrid(
                np.arange(0, h, sample_rate),
                np.arange(0, w, sample_rate),
                np.arange(0, d, sample_rate)
            )
            
            # Create a combined mask for all selected regions
            combined_mask = np.zeros_like(mri_data)
            
            # Plot each region with its specific color
            for region in regions:
                if region in segmentation:
                    mask = segmentation[region]
                    color = self.color_map.get(region, self.color_map['default'])
                    
                    # Downsample the mask for performance
                    mask_sampled = mask[::sample_rate, ::sample_rate, ::sample_rate]
                    
                    # Get coordinates where mask is active
                    x_coords = x[mask_sampled > 0.5]
                    y_coords = y[mask_sampled > 0.5]
                    z_coords = z[mask_sampled > 0.5]
                    
                    # Plot the region as a scatter plot
                    ax.scatter(x_coords, y_coords, z_coords, c=[color[:3]], alpha=color[3], s=5)
                    
                    # Update combined mask
                    combined_mask = np.maximum(combined_mask, mask)
            
            # Set labels and title
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title('3D Visualization of Brain Regions')
            
            # Set equal aspect ratio
            max_range = max([h, w, d])
            ax.set_xlim(0, h)
            ax.set_ylim(0, w)
            ax.set_zlim(0, d)
            
            # Convert plot to image
            buf = BytesIO()
            plt.savefig(buf, format='png', dpi=150)
            buf.seek(0)
            img_data = base64.b64encode(buf.read()).decode('utf-8')
            plt.close(fig)
            
            # Return the visualization data
            return {
                'format': 'png',
                'data': img_data,
                'metadata': {
                    'regions': regions,
                    'dimensions': mri_data.shape,
                    'type': '3d_render'
                }
            }
            
        except Exception as e:
            logger.error(f"Error generating 3D render: {str(e)}")
            return {
                'format': 'error',
                'data': str(e),
                'metadata': {
                    'regions': regions,
                    'dimensions': mri_data.shape,
                    'type': '3d_render'
                }
            }
    
    def _generate_slice_view(self, 
                            mri_data: np.ndarray, 
                            segmentation: Dict[str, np.ndarray],
                            regions: List[str],
                            slice_indices: Optional[Tuple[int, int, int]] = None) -> Dict:
        """
        Generate a multi-slice view of the MRI data with segmentation overlays.
        
        Args:
            mri_data: 3D numpy array containing the MRI scan
            segmentation: Dictionary mapping region names to binary masks
            regions: List of regions to include in visualization
            slice_indices: Indices for axial, coronal, and sagittal slices (optional)
            
        Returns:
            Dictionary containing the slice visualization data
        """
        try:
            # Get dimensions of the data
            h, w, d = mri_data.shape
            
            # If slice indices not provided, choose middle slices
            if slice_indices is None:
                axial_idx = h // 2
                coronal_idx = w // 2
                sagittal_idx = d // 2
            else:
                axial_idx, coronal_idx, sagittal_idx = slice_indices
            
            # Create a figure with three subplots (axial, coronal, sagittal)
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Get slices
            axial_slice = mri_data[axial_idx, :, :]
            coronal_slice = mri_data[:, coronal_idx, :]
            sagittal_slice = mri_data[:, :, sagittal_idx]
            
            # Plot MRI slices as grayscale background
            axes[0].imshow(axial_slice.T, cmap='gray')
            axes[1].imshow(coronal_slice.T, cmap='gray')
            axes[2].imshow(sagittal_slice, cmap='gray')
            
            # Overlay segmentation for each region
            for region in regions:
                if region in segmentation:
                    mask = segmentation[region]
                    color = self.color_map.get(region, self.color_map['default'])
                    
                    # Get masks for each slice
                    axial_mask = mask[axial_idx, :, :]
                    coronal_mask = mask[:, coronal_idx, :]
                    sagittal_mask = mask[:, :, sagittal_idx]
                    
                    # Create colored overlays
                    axial_overlay = np.zeros((*axial_mask.T.shape, 4))
                    coronal_overlay = np.zeros((*coronal_mask.T.shape, 4))
                    sagittal_overlay = np.zeros((*sagittal_mask.shape, 4))
                    
                    # Set color for active regions
                    axial_overlay[axial_mask.T > 0.5] = color
                    coronal_overlay[coronal_mask.T > 0.5] = color
                    sagittal_overlay[sagittal_mask > 0.5] = color
                    
                    # Add overlays to plots
                    axes[0].imshow(axial_overlay, alpha=color[3])
                    axes[1].imshow(coronal_overlay, alpha=color[3])
                    axes[2].imshow(sagittal_overlay, alpha=color[3])
            
            # Set titles
            axes[0].set_title(f"Axial Slice (z={axial_idx})")
            axes[1].set_title(f"Coronal Slice (y={coronal_idx})")
            axes[2].set_title(f"Sagittal Slice (x={sagittal_idx})")
            
            # Remove axis ticks
            for ax in axes:
                ax.set_xticks([])
                ax.set_yticks([])
            
            plt.tight_layout()
            
            # Convert plot to image
            buf = BytesIO()
            plt.savefig(buf, format='png', dpi=150)
            buf.seek(0)
            img_data = base64.b64encode(buf.read()).decode('utf-8')
            plt.close(fig)
            
            # Return the visualization data
            return {
                'format': 'png',
                'data': img_data,
                'metadata': {
                    'regions': regions,
                    'slice_indices': {
                        'axial': axial_idx,
                        'coronal': coronal_idx,
                        'sagittal': sagittal_idx
                    },
                    'type': 'slice_view'
                }
            }
            
        except Exception as e:
            logger.error(f"Error generating slice view: {str(e)}")
            return {
                'format': 'error',
                'data': str(e),
                'metadata': {
                    'regions': regions,
                    'type': 'slice_view'
                }
            }
    
    def _generate_surface_render(self, 
                                segmentation: Dict[str, np.ndarray],
                                regions: List[str]) -> Dict:
        """
        Generate a surface rendering of segmented brain regions.
        
        Args:
            segmentation: Dictionary mapping region names to binary masks
            regions: List of regions to include in visualization
            
        Returns:
            Dictionary containing the surface visualization data
        """
        try:
            # In a real implementation, you would extract surfaces using marching cubes
            # and render them with a library like VTK
            # For demonstration, we'll create a simplified representation

            # Create a simple HTML visualization using X3DOM
            # This is a placeholder - real implementation would generate actual 3D surfaces
            html = """
            <!DOCTYPE html>
            <html>
            <head>
                <title>Brain Surface Visualization</title>
                <script src="https://www.x3dom.org/download/x3dom.js"></script>
                <link rel="stylesheet" href="https://www.x3dom.org/download/x3dom.css">
            </head>
            <body>
                <h1>3D Surface Visualization of Brain Regions</h1>
                <x3d width="800px" height="600px">
                    <scene>
                        <viewpoint position="0 0 10" orientation="0 0 0 0"></viewpoint>
                        <background skyColor="0.2 0.2 0.2"></background>
            """
            
            # For each region, create a simplified 3D representation
            for i, region in enumerate(regions):
                if region in segmentation:
                    # Get color for the region
                    color = self.color_map.get(region, self.color_map['default'])
                    
                    # Calculate a simple offset for visual separation of regions
                    offset_x = (i - len(regions)/2) * 3
                    

                    # Create a simple sphere as a placeholder for the actual surface
                    html += f"""
                        <transform translation="{offset_x} 0 0">
                            <shape>
                                <appearance>
                                    <material diffuseColor="{color[0]} {color[1]} {color[2]}" 
                                              transparency="{1-color[3]}"></material>
                                </appearance>
                                <sphere radius="1.5"></sphere>
                            </shape>
                            <transform translation="0 -2 0">
                                <shape>
                                    <appearance>
                                        <material diffuseColor="1 1 1"></material>
                                    </appearance>
                                    <text string="{region}" solid="true">
                                        <fontstyle size="0.5"></fontstyle>
                                    </text>
                                </shape>
                            </transform>
                        </transform>
                    """
            
            # Close the HTML document
            html += """
                    </scene>
                </x3d>
                <div>
                    <p>Note: This is a simplified visualization. In a real application, 
                    actual surface meshes would be generated from the segmentation data.</p>
                </div>
            </body>
            </html>
            """
            
            # Return the visualization data
            return {
                'format': 'html',
                'data': html,
                'metadata': {
                    'regions': regions,
                    'type': 'surface_render'
                }
            }
            
        except Exception as e:
            logger.error(f"Error generating surface render: {str(e)}")
            return {
                'format': 'error',
                'data': str(e),
                'metadata': {
                    'regions': regions,
                    'type': 'surface_render'
                }
            }
    
    def create_animation(self, 
                        mri_data: np.ndarray,
                        segmentation: Dict[str, np.ndarray],
                        regions: List[str],
                        output_format: str = 'gif') -> Dict:
        """
        Create an animation showing rotating 3D visualization or sequential slices.
        
        Args:
            mri_data: 3D numpy array containing the MRI scan
            segmentation: Dictionary mapping region names to binary masks
            regions: List of regions to include in visualization
            output_format: Format of the animation ('gif' or 'mp4')
            
        Returns:
            Dictionary containing the animation data
        """
        try:
            # This is a simplified implementation
            # In a real implementation, you would create actual animations
            
            # Create a series of frames
            frames = []
            frame_count = 20
            
            # Generate rotation frames
            h, w, d = mri_data.shape
            
            for i in range(frame_count):
                # Calculate slice index based on frame number
                slice_idx = int((i / frame_count) * d)
                
                # Create slice visualization
                slice_data = self._generate_slice_view(
                    mri_data, 
                    segmentation, 
                    regions, 
                    (h//2, w//2, slice_idx)
                )
                
                if slice_data['format'] != 'error':
                    # Extract image data
                    frames.append(slice_data['data'])
            
            # Create a simple GIF animation
            # In a real implementation, you would use a library like imageio
            
            # For now, just return the first frame with metadata
            return {
                'format': output_format,
                'data': frames[0] if frames else None,
                'metadata': {
                    'regions': regions,
                    'frame_count': len(frames),
                    'dimensions': mri_data.shape,
                    'type': 'animation'
                }
            }
            
        except Exception as e:
            logger.error(f"Error creating animation: {str(e)}")
            return {
                'format': 'error',
                'data': str(e),
                'metadata': {
                    'regions': regions,
                    'type': 'animation'
                }
            }
    
    def highlight_abnormalities(self,
                              mri_data: np.ndarray,
                              segmentation: Dict[str, np.ndarray],
                              abnormalities: Dict[str, Dict],
                              output_type: str = 'slice_view') -> Dict:
        """
        Create a visualization highlighting detected abnormalities.
        
        Args:
            mri_data: 3D numpy array containing the MRI scan
            segmentation: Dictionary mapping region names to binary masks
            abnormalities: Dictionary of detected abnormalities and their properties
            output_type: Type of visualization to generate
            
        Returns:
            Dictionary containing the visualization data
        """
        try:
            # Get dimensions of the data
            h, w, d = mri_data.shape
            
            # Create a figure with three subplots (axial, coronal, sagittal)
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Determine optimal slice indices based on abnormalities
            # For simplicity, we'll just use the middle slices for now
            axial_idx, coronal_idx, sagittal_idx = h//2, w//2, d//2
            
            # If abnormalities are provided, find the best slices to show them
            if abnormalities:
                for abnormality, info in abnormalities.items():
                    if 'region' in info and info['region'] in segmentation:
                        # Find center of mass of the region
                        mask = segmentation[info['region']]
                        from scipy import ndimage
                        center = ndimage.center_of_mass(mask)
                        if not np.isnan(center).any():
                            axial_idx, coronal_idx, sagittal_idx = [int(c) for c in center]
            
            # Get slices
            axial_slice = mri_data[axial_idx, :, :]
            coronal_slice = mri_data[:, coronal_idx, :]
            sagittal_slice = mri_data[:, :, sagittal_idx]
            
            # Plot MRI slices as grayscale background
            axes[0].imshow(axial_slice.T, cmap='gray')
            axes[1].imshow(coronal_slice.T, cmap='gray')
            axes[2].imshow(sagittal_slice, cmap='gray')
            
            # Define special color for abnormalities (bright red)
            abnormality_color = (1.0, 0.0, 0.0, 0.7)  # Red with high opacity
            
            # Overlay segmentation for regions with abnormalities
            for abnormality, info in abnormalities.items():
                if 'region' in info and info['region'] in segmentation:
                    region = info['region']
                    mask = segmentation[region]
                    
                    # Get masks for each slice
                    axial_mask = mask[axial_idx, :, :]
                    coronal_mask = mask[:, coronal_idx, :]
                    sagittal_mask = mask[:, :, sagittal_idx]
                    
                    # Create colored overlays
                    axial_overlay = np.zeros((*axial_mask.T.shape, 4))
                    coronal_overlay = np.zeros((*coronal_mask.T.shape, 4))
                    sagittal_overlay = np.zeros((*sagittal_mask.shape, 4))
                    
                    # Set color for active regions
                    axial_overlay[axial_mask.T > 0.5] = abnormality_color
                    coronal_overlay[coronal_mask.T > 0.5] = abnormality_color
                    sagittal_overlay[sagittal_mask > 0.5] = abnormality_color
                    
                    # Add overlays to plots
                    axes[0].imshow(axial_overlay)
                    axes[1].imshow(coronal_overlay)
                    axes[2].imshow(sagittal_overlay)
                    
                    # Add annotations
                    confidence = info.get('confidence', 0) * 100
                    axes[0].text(5, 15, f"{abnormality} ({confidence:.0f}%)", 
                                color='white', fontsize=10, backgroundcolor='black')
            
            # Set titles
            axes[0].set_title(f"Axial Slice (z={axial_idx})")
            axes[1].set_title(f"Coronal Slice (y={coronal_idx})")
            axes[2].set_title(f"Sagittal Slice (x={sagittal_idx})")
            
            # Remove axis ticks
            for ax in axes:
                ax.set_xticks([])
                ax.set_yticks([])
            
            plt.tight_layout()
            
            # Convert plot to image
            buf = BytesIO()
            plt.savefig(buf, format='png', dpi=150)
            buf.seek(0)
            img_data = base64.b64encode(buf.read()).decode('utf-8')
            plt.close(fig)
            
            # Return the visualization data
            return {
                'format': 'png',
                'data': img_data,
                'metadata': {
                    'abnormalities': list(abnormalities.keys()),
                    'slice_indices': {
                        'axial': axial_idx,
                        'coronal': coronal_idx,
                        'sagittal': sagittal_idx
                    },
                    'type': 'abnormality_highlight'
                }
            }
            
        except Exception as e:
            logger.error(f"Error highlighting abnormalities: {str(e)}")
            return {
                'format': 'error',
                'data': str(e),
                'metadata': {
                    'abnormalities': list(abnormalities.keys()) if abnormalities else [],
                    'type': 'abnormality_highlight'
                }
            }
    
    def export_to_format(self, visualization_data: Dict, format: str = 'nifti') -> Dict:
        """
        Export visualization to a specific file format.
        
        Args:
            visualization_data: Visualization data dictionary
            format: Target export format ('nifti', 'dicom', 'obj', etc.)
            
        Returns:
            Dictionary with export status and data
        """
        try:
            # This is a placeholder for actual export functionality
            # In a real implementation, you would convert the data to the specified format
            
            if format == 'nifti':
                # Simulate NIfTI export
                return {
                    'status': 'success',
                    'format': 'nifti',
                    'message': 'NIfTI file would be generated here.'
                }
                
            elif format == 'dicom':
                # Simulate DICOM export
                return {
                    'status': 'success',
                    'format': 'dicom',
                    'message': 'DICOM series would be generated here.'
                }
                
            elif format == 'obj':
                # Simulate OBJ (3D model) export
                return {
                    'status': 'success',
                    'format': 'obj',
                    'message': 'OBJ file would be generated here.'
                }
                
            else:
                return {
                    'status': 'error',
                    'format': format,
                    'message': f'Unsupported export format: {format}'
                }
                
        except Exception as e:
            logger.error(f"Error exporting to {format}: {str(e)}")
            return {
                'status': 'error',
                'format': format,
                'message': str(e)
            }
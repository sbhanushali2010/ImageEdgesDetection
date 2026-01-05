#include <stdio.h>
#include <stdlib.h>
#include "lodepng.h"
#include <math.h>

__global__ void sobelKernel(unsigned char * input, unsigned char * output, unsigned int width, unsigned int height){

	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

   	if(x >= width || y >= height)return;
   	
   	int Gx[3][3] = {{-1 , -2, -1},
   			{0 , 0, 0},
   			{1 , 2, 1}};
   	int Gy[3][3] = {{-1, 0, 1},
   			{-2, 0, 2},
   			{-1, 0, 1}};
   			
   	float ValueX = 0;
   	float ValueY = 0;
   	
   	for(int i = -1; i <= 1; i++){
   		for(int j = -1; j <= 1; j++){
   			
   			int currentX = x + j;
   			int currentY = y + i;
   			
   			unsigned char pixel = 0;
   			
   			if(currentX >= 0 && currentX < width && currentY >= 0 && currentY < height){
   			//x is column and y is rows
   				int idx = (currentY * width + currentX) * 4;
   				pixel = (unsigned char)(0.299f * input[idx] + 0.587f * input[idx + 1] + 0.114f * input[idx + 2]);
   				//green = 0.587(60%), red= 0.299(30%), blue = 0.114 (11%) - luminance formula
   			}
   			
   			ValueX += pixel * Gx[i + 1][j + 1];
   			ValueY += pixel * Gy[i + 1][j + 1];
   			//to make the index positive
   		}
   	
   	}
   	
   	float magnitude = sqrtf((ValueX * ValueX) + (ValueY * ValueY));
   	
   	if(magnitude > 255) magnitude = 255;
   	
   	int outIdx = (y * width + x) * 4;
   	output[outIdx] = (unsigned char)magnitude; //r
   	output[outIdx + 1] = (unsigned char)magnitude; //g
   	output[outIdx + 2] = (unsigned char)magnitude; //b
   	output[outIdx + 3] = 255; //alpha
   	

}

int main(int argc, char ** argv){
	
	if(argc < 3){
		printf("Usage Instruction: %s <input.png> <output.png\n>", argv[0]);
		return 1;
	}
	
	unsigned char * cpuImage = NULL, *gpuInput = NULL, *gpuOutput = NULL;
	unsigned int width, height;
	char * filename = argv[1];
	char * newFilename = argv[2]; 
	
	unsigned int error = lodepng_decode32_file(&cpuImage, &width, &height, filename); //error number from lodepng file(Mr. patel mentioned this in the week9)
	if(error){
		printf("Decoder error %u: %s\n", error, lodepng_error_text(error));
		return 1;
	}
	    
	int arraySize = width*height*4;
	int memorySize = arraySize * sizeof(unsigned char);
	unsigned char *cpuOutput = (unsigned char*) malloc(memorySize);
    
	cudaMalloc((void **) &gpuInput, memorySize);
	cudaMalloc((void **) &gpuOutput, memorySize);
  
	cudaMemcpy(gpuInput, cpuImage, memorySize, cudaMemcpyHostToDevice);
   
	sobelKernel<<<dim3((width + 15) / 16, (height + 15)/ 16), dim3(16, 16)>>>(gpuInput, gpuOutput, width, height);
	cudaDeviceSynchronize();
    
	cudaMemcpy(cpuOutput, gpuOutput, memorySize, cudaMemcpyDeviceToHost);
    
	lodepng_encode32_file(newFilename, cpuOutput, width, height);
	
	free(cpuImage);
	free(cpuOutput);
	cudaFree(gpuInput);
	cudaFree(gpuOutput);
	
	printf("Processing Complete. Saved to: %s\n", newFilename);
	    
	return 0;
}


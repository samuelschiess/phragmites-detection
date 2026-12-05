# Phragmites Mapping Project

![Predicted Optimized](assets/predicted_opt.png "Predicted Optimized") ![True](assets/true_heatmap.png "True")

*Predicted Map (left) -------   True Map (right)*

## Project Goal

This project created an image detection model aimed at identifying phragmites around the Great Salt Lake. These invasive reeds choke out other native species, absorb much more water than native species, and can block water from flowing into the Great Salt Lake, which is concerning considering the lake’s state of decline [see Utah News Dispatch article from 2026](https://utahnewsdispatch.com/2026/05/29/what-are-phragmites-and-why-does-utah-burn-them-next-to-the-great-salt-lake/). Agencies need data on the location of these invasive plants to help them decide where to focus resources for removing them. My goal is to enable citizen scientists to gather many images from the field, let the model identify which ones contain invasive phragmites, and then easily create a map of phragmites from these results. 

## The Dataset

This model was trained on a custom phragmites dataset. This dataset was combined by myself, using images referenced by the Global Biodiversity Information Facility (GBIF). GBIF is a network of biological information funded by world governments. They have a database of hundreds of millions of species occurrence records – referencing images hosted on trusted 3rd parties such as university datasets and iNaturalist. The full list of citations can be found in the dataset. I used their ‘occurrences’ API to pull a list of human observation images of invasive phragmites, native phragmites, reed canary grass, cattails, and bulrushes (plus more species classes I identified later in the process). Then I wrote some code to loop through these occurrence records and download the images to my hard drive. The citation data for all these images is included at this link [here](https://drive.google.com/drive/folders/13Q_BfMR-acM7HWiO2Cc0DiDD7xLB9R1d?usp=sharing).

I chose this dataset because it’s the largest dataset of labelled phragmites images that I could find, and I wanted to see if I could apply a model trained on this clean, labelled dataset to messier images that I took myself later. To prepare it for modelling, I sorted them into train/val/test splits of 70%, 15%, and 15% sizes, respectively. I had to be careful not to split up images from the same ‘observation’ across different datasets. Multiple images of the same exact plants on the same exact day spread across train, val, and test sets are examples of data leakage. To avoid this, I used location data from GBIF to assign each image to a spatial block and made my train/val/test splits so that images within a given block were always kept together. 

The dataset had severe class imbalances, based on available images. I wanted to use as many images as possible and so avoided under-sampling the majority classes. Instead, I used a weighted random sampler from the PyTorch library to make sure the model was seeing balanced amounts of each class. I also used the transforms library to apply data augmentation to the training dataset with random cropping, flips, and color jitter. The hold-out evaluation datasets were not augmented in this way.  

In addition to this prelabelled dataset, I took over 3,000 images of plants along the Jordan River Trail. Then, I hand labelled them by sorting them into ‘phragmites’ and ‘no_phragmites’ subfolders. There was some grey area between these classes when phragmites were heavily occluded, blurry, in shadows, distant, or took a very small portion of the frame. In general, if I could tell myself that a blurry patch of the image was phragmites, I labelled it as such even if I didn’t have much faith that the model would too. If I knew a blurry patch was phragmites because of other nearby photos where that same patch was much clearer, but I couldn’t reasonably tell they were phragmites from the image itself, I labelled it as ‘no_phragmites’. Another difference between this field_dataset and the original dataset was the number of plants in them. The images in the original dataset include **some** random other plants in them, but the main species generally took a *majority* of the space in these images. The field dataset images often had **many** other species in them, and the phragmites often take a *minority* of the space in an image. These images were much noisier than the prelabelled images, but they were much more like the images my intended use case would use, and were a valuable tool for evaluation.

Data used for training and evaluating this model can be found at this link [here](https://drive.google.com/drive/folders/13Q_BfMR-acM7HWiO2Cc0DiDD7xLB9R1d?usp=sharing) (note that I have left the GBIF images out for now, though the folder structure remains. I will include GBIF images after I filter out the ones not licensed for me to redistribute)

## How The Model Was Trained

I chose to fine-tune a Resnet18 model for this project. I chose this architecture because it still holds up today for image classification, even in the wake of transformer architectures [see article here](https://pub.towardsai.net/smarter-not-bigger-how-perforation-lets-resnet-18-perform-like-resnet-34-194d5f8acba3). At one point I considered using the Yolo architecture so that I could point to where exactly a phragmites showed up in the image. You can see yolo in the name of some of my folders still because of this. I pivoted to Resnet18 because I realized that pointing to the exact location of phragmites *within an image* was both unnecessary (I wanted a heat map showing where images *themselves* were located, and that only needed a simple positive/negative classification) and it was surprisingly difficult to draw bounding boxes on these plants. Even in the relatively clean GBIF images, phragmites are often sparse, occluded, criss-crossing, spread throughout a blurry background, and individual plants/leaves often trace large arches that prevent even the most creatively placed oriented bounding boxes from capturing them without also capturing a lot of background space. I found myself creating dozens of bounding boxes for some individual reeds within an image of many reeds, which took an insane amount of time and did not allow the model to converge well. Yolo was not a good tool for this problem. Resnet18 on the other hand, stood out as being quick and capable. 

I optimized my hyperparameters before training, using Optuna search. Those hyperparameters were then used to train the model using ‘BCEWithLogitsLoss’ as my loss function. I used this because, even though I was training the model on single-label images, ultimately, I wanted it to be able to handle multi-label images in my field dataset described above. An image in the field dataset may have a large amount of cheatgrass, for example, but still have phragmites present. I didn’t want the model to see that cheatgrass and immediately discard the possibility of phragmites also being present. I wanted the model to independently rank the probability of all training classes in these images, so that the presence of one class didn’t preclude the presence of another. Note that I trained the model on several different classes to help it understand how to differentiate between species but ultimately ignored the scores of all classes except phragmites when I applied this model to the field dataset. 

Things I did to optimize the training of this model included making sure torch had Cuda enabled on my machine so that it would run on my GPU rather than my CPU. I also used the command nvidia-smi repeatedly to check my GPU usage during a short trial training run and found that my GPU usage was very low (sometimes as high as 75% but usually much lower and sometimes even 0%). This command also told me I was using 2811MiB out of the total 12288MiB of memory on my graphics card. Plus, I learned I was using 155W out of 350W available watts. Since my GPU was starved of data, I knew that the data loader was probably the chokepoint. I tried setting the num_workers parameter, the pin_memory parameter, and the persistent_workers parameter to various values. When that still didn’t speed up training, I pre-resized all my images on the disk to make the process faster. This brought my GPU utilization up to a consistent 98%, and made training runs take hours instead of days.  

I made several different training runs, experimenting with various classes present, and loss functions. In general, the original validation and testing sets (from the clean GBIF photos) got good scores every time, but results on the field dataset varied. Adding more classes and images from GBIF to the training runs generally improved results on the field dataset. Switching to multilabel classification also improved results. I also stopped compressing the whole image from my field dataset to feed into the model and instead took many cropped ‘tiles’ from that image, fed those individually to the model, and then averaged the top two tiles phragmites scores to make my final prediction. The idea behind this was to ensure that small, off-center occurrences of phragmites got a chance to appear larger and more centered, like in the original dataset. Averaging the top two was chosen over simply scoring based on the top one tile and over taking a count of all tiles scoring over 0.5, because when I compared them on a precision recall curve, the top two strategy generally gave me the best scores. See model5’s curves below:

![Model5 Precicsion Recall Curves](assets/model5_prec_rec_curves.png "Model5 Precicsion Recall Curves")

*Figure 1. Precision Recall Curve comparing performance of different tiling strategies*

My original dataset had separate classes for native phragmites and invasive phragmites. Ultimately, I chose to only identify the presence of any type of phragmites rather than differentiating in the final score, by taking the scores of both native and invasive classes and reporting the higher one. I did this because the species were very difficult to differentiate between (for both my model and my own eyes), and because hybrids of these two species exist, which I didn’t know how to handle. In the future, experts may be able to gather and label enough images of true natives (Phragmites australis subsp. americanus), true invasives (Phragmites australis subsp. australis), and hybrids (?) to successfully train a model that differentiates between them, but that was outside my scope. The majority of phragmites along the Jordan River trail are invasive, and an algorithm that picks out all phragmites should still be useful.

Interestingly, when I tried to combine the native and invasive classes into one class for training, results on my field dataset were noticeably worse (model4). After seeing this, I hypothesized that getting the model to attempt differentiating between types of phragmites helped it identify it better, and so I undid the change, and expanded my dataset to include several other phragmites species (model5). Training on this data was better than model4, but not quite better than model3, which I ended up selecting as my final model. In the future, other combinations of phragmites species could be included in experiments to see if the model could be improved further. 

## How Results Were Evaluated

Results were first evaluated on the test dataset, with similar results as the train and validation sets. However, this was not interesting to me since I wanted to see how the model did on messier images: images that one could passively take while traveling along a waterway, as opposed to the photos from GBIF which were generally focused clearly on phragmites that were generally close to the camera, in good lighting, and put in the center of the frame. So, I also evaluated results on the field_dataset described earlier.

On my field_images dataset, the images that I personally took along the Jordan River trail, there was a positive class percentage of 29.4%. Because the classes were imbalanced, simple accuracy scores were inflated and not helpful. I chose to focus on precision, recall, and f1 scores, with an extra emphasis on f1 scores, since I was able to make an argument for the importance of both precision and recall. 

Precision was important to me because it minimized false positives, over false negatives, and because the goal of the model is to mark the positive phragmites images on a map. Since the largest stands of phragmites in my field_images dataset were spread over many sequential photos, and these stands are the most important stands to find and remove, a few false negatives wouldn’t prevent a clear hotspot from showing in the map, as long as most of the phragmites images were true positives. In contrast, if all the phragmites were correctly labelled as positive, but many false positives were also scattered around the map, that would make the map messier, and large stands would be less clear. Therefore, precision was very important to me. 

Recall was important to me because most of these images were usually classified as negative, and a small set was classified as positive. When a user uses this model, and they wanted to verify the positive images, it would be much easier for them to filter a few false positives out of a small set of positive classifications than it would be to filter out a few false negatives out of a larger set of negative classifications. If a land manager wanted to send workers to the location of positive images to eradicate the phragmites present, it would be easy for them to look at those images and double-check results before sending someone there. On the flip side, if they suspected that large phragmites were not being identified and scanned through all the negative images to find them, they would have to scan through so many images as to make the model useless: they may as well have taken the time to scan them all manually from the start. Therefore, recall was very important to me.  

Since both precision and recall were important to me, I tuned my threshold to maximize the F1 score, a metric that balances both precision and recall. Of all the models I trained, Model3 achieved the highest score of 0.6. I also scanned through the images that were classified correctly for an anecdotal evaluation. Many of the false negatives were ‘trickier’ images which were heavily occluded, blurry, in shadows, distant, or took a very small portion of the frame:
 
![Figure 2](assets/fig2.jpg "Figure 2")

*Figure 2. A false negative example. The phragmites were small and blurry*

![Figure 3](assets/fig3.jpg "Figure 3")

*Figure 3. A false negative example.*	

![Figure 4](assets/fig4.jpg "Figure 4")

*Figure 4. A false negative example.*

Some of these could be fixed by applying additional fine-tuning on a portion of my field_dataset. Some could possibly be fixed by experimenting with my tiling: phragmites that only show in one tile won’t get picked up by my ‘top two’ tiling strategy. I could even apply heavier data augmentation during the training process: random brightness and random blurriness are the next two augmentations I want to experiment with. Others could be fixed by taking photos from within the river, either by boat or drone, in order to get phragmites that are closer to the camera. Some of these could be avoided altogether by using a better camera than the one in my smartphone.

The true positive images were usually the ‘easier’ phragmites to spot:

![Figure 5](assets/fig5.jpg "Figure 5")

*Figure 5. A true positive example. These were easy to spot.*

![Figure 6](assets/fig6.jpg "Figure 6")

*Figure 6. A true positive example. These were easy to spot.*

![Figure 7](assets/fig7.jpg "Figure 7")

*Figure 7. A true positive example. These were easy to spot.*

## Deployment and Field Demo

This model could be deployed by land managers to locate and monitor phragmites populations along riverways. I demonstrated the use of this model by walking and biking along the Jordan River trail, while pointing my phone camera at the river and making it automatically take a photo every second. This gave me a series of images that I fed through this model to show where phragmites were, and then to create a heat map of phragmites based on those positive images (see left image below). For comparison, I hand-labelled those images to create a ground truth heat map (see right image below). 

![Predicted Unoptimized](assets/predicted_unopt.png "Predicted Unoptimized") ![True](assets/true_heatmap.png "True")

*Figure 8. Predicted Map (left) -------   Figure 9. True Map (right)*

Note that the predicted map on the left has numerous blue areas where sparse, individual photos were falsely identified to have phragmites. Yet many of the denser red and yellow areas correlate with the real red and yellow areas on the right. This model is far from perfect, but still can give a general sense of where the worst phragmites stands are. Also, please note that this map is generated from a camera pointing in one direction: in some instances I may have missed phragmites that were on the opposite side of me. This could be avoided by using multiple cameras while taking field_photos in the future. I should also admit that using the full field dataset to evaluate different models and tiling strategies may have resulted in some amount of data leakage. To get an even better model, this could be evaluated on more data that wasn’t involved in this process. Data from other locations and from other seasons could be helpful as well. 

For me, walking and biking along a paved trail was the most accessible way to demonstrate this. But similar photos could also be taken from motorized vehicles, from drones, or even from kayaks floating down the river. Land managers could send anyone, even those without any knowledge of plant identification, to travel along their waterways at regular intervals, and use this model to convert those images into a map that shows problem areas they may need to address. These methods may provide better results.

## Goal Of Optimizing The First Model

Optimizing this model could be useful in many different ways. If a user wanted to deploy this model to edge devices such as phones or drones, the model would need to be optimized to run on CPUs. I believe that deploying the model directly to these devices is unnecessary, since device storage is cheap, so using these edge devices to simply take and store photos, then move them to a computer for inference with better hardware and a wired power rather than a battery. But even in this scenario, not all users will have a GPU on their machine, so optimizing it for CPUs is still necessary. Because of this, I decided to quantize my model. 

I downloaded a quantizable format of Resnet18 from torchvision.models.quantization, then loaded my best model weights, model3, to that architecture. From there I used 300 images of my validation set to calibrate the quantization, and used the “fbgemm” engine for quantization, essentially shrinking my model parameters from 32 bit to 8 bits, reducing the size of the model from 42.7 MB to 10.7 MB. This optimized model was able to run on my cpu instead of my GPU to classify 3909 images from my field dataset in 31 minutes and 13 seconds. Running the unoptimized version on my CPU took over twice as long: 77 minutes and 54 seconds. It was interesting that reducing the model to a quarter of its original size didn’t reduce the time to a quarter of the original. Instead, it only reduced the time much less than that. This could be because the image processing pipeline itself was a bottleneck, or because the architecture of my CPU simply can’t exploit the size improvements of this model in a linear way. It might be both.

The results of this quantized model were roughly the same as the unquantized model. At threshold 0.965, it achieved precision of 0.502, recall of 0.738, and F1 of 0.598. Precision went down by 0.11; recall went up by 0.15; and the F1 score went down by 0.002.  The heatmap generated from these results also appears similar; see the quantized map on the left, and the unquantized map on the right:

![Optimized Heatmap](assets/predicted_opt.png "Optimized Heatmap") ![Unoptimized Heatmap](assets/predicted_unopt.png "Unoptimized Heatmap")

*Figure 10. Predicted Map, quantized (left) ---------- Figure 11. Predicted Map, not quantized (right)*

I will be improving this model periodically as I gather new data and experiment with my hyperparameters. Suggestions are welcome!

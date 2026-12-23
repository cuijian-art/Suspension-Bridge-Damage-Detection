# ASL-SSDA
Semi supervised domain adaptation training code for cross domain damage identification of suspension bridges. Training includes dual classifier supervised learning, pseudo label consistency training, adversarial entropy, and MMD feature alignment.
##Run
Python 3.10 or 3.11. Execute the following command in this directory to replace the path with the actual location.
~~~powershell
python -m pip install -r requirements.txt
python train.py --data-root "path/to/images" --splits "path/to/splits" --output runs/bridge
~~~
By default, ResNet-34, CPU, and FP32 are used. You can use '-- device CUDA' to select the GPU, and use '-- weights path/to/weights. psh' to specify the local backbone weights. Randomly initialize when omitting weights. Use 'python train. py -- help' to view the remaining parameters.
##Data List
`--Splits' points to a directory containing the following plain text files.
|File | Content|
| --- | --- |
|` source. txt ` | Source domain annotation sample|
|Target_1abeled. txt | A small number of labeled samples in the target domain|
|Unlabeled. txt | Target domain unlabeled samples for adaptation|
|` validation. txt ` | Target domain validation sample, used to select checkpoints|
|` test. txt ` | Optional independent target domain test samples|
Write 'Relative Image Path Integer Category ID' for each labeled line. The path is relative to the '-- data root', and the source and target domains use the same set of category IDs. The number of categories is inferred from the source domain list. The image paths of each list should not overlap with each other. When providing 'test. txt', 'unlabeled. txt' can only write the image path per line. When omitting 'test. txt', conduct a conduction test using an unlabeled training pool. 'unlabeled. txt' must be accompanied by test labels, which will be hidden during training reading.
The running directory includes partition checks, training logs, optimal checkpoint, testing metrics, and prediction results. The category index in the model representation file can be reverted back to the original category ID through the 'class_ids' in it.
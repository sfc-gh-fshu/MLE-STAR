Here is the English text extracted from **Appendix A** and **Appendix E** describing each Agent's role, input/output, and intended behavior, corresponding to the prompts provided in the paper.

### 1. Initialization Phase

* **Retriever Agent ()**
> "MLE-STAR starts by generating an initial solution. Here, we propose using web search as a tool for MLE-STAR first to retrieve M state-of-the-art models for the given task. Specifically, MLE-STAR leverages a retriever agent  with the above prompt (Figure 9).  takes task description  as input and retrieves M pairs of . Here, we guide MLE-STAR to generate the retrieved result as structured output (i.e., JSON)." 
> 
> 


* **Candidate Evaluation Agent ()**
> "MLE-STAR uses candidate evaluation agent  to evaluate the performance of the retrieved model. As shown in Figure 10, by taking task description , model description (model), and corresponding code example ,  generates a Python script. The Python script for the retrieved model evaluation is guided to be relatively simple, and to contain the evaluation result computed on a hold-out validation set. In addition, if there are too many training samples,  uses the subset of training sample for faster execution." 
> 
> 


* **Merger Agent ()**
> "MLE-STAR leverages an agent  to merge the retrieved models into a consolidated initial solution. As shown in Figure 11, this process is done sequentially, where the prompt guides the agent to integrate the reference code (i.e., the best candidate model code among the models that are not merged yet) into the base code (i.e., the current candidate merged script). The output of  is a Python script, which will be the next candidate merged script." 
> 
> 



### 2. Code Block Refinement Phase

* **Ablation Study Agent ()**
> "To effectively explore specialized improvement strategies, MLE-STAR identifies and targets specific code blocks. This code block selection is guided by an ablation study performed by an agent . As shown in Figure 12,  generates a Python code designed to perform an ablation study on current solution. The prompt guides the agent to modify or disable specific component. Moreover, to encourage exploration of different pipeline parts, the summaries of previous ablation studies are also used as valuable feedback." 
> 
> 


* **Ablation Summarization Agent ()**
> "After executing the code for an ablation study, denoted as  the output result  is produced. Since  often contains content unrelated to the ablation (for example, printing the loss value across training epochs), a summarization module  is utilized with the prompt mentioned above (Figure 13). This module takes  and  as input to summarize and parse the ablation study results. Here,  is also used because it provides information about the modification." 
> 
> 


* **Extractor Agent ()**
> "MLE-STAR uses an extractor module  to analyze the  and then identify the code block . As shown in Figure 14,  takes the summary of the ablation study, current solution code, and the previously refined code blocks as input, and is guided to output the code block which has the most significant impact on performance. Here, the initial plan for refining the extracted code block is also generated." 
> 
> 


* **Coder Agent ()**
> "The implementation of code block refinement is done by , which takes the extracted code block and the refinement plan as input, and outputs the refined code block." 
> 
> 


* **Planner Agent ()**
> "To discover potentially more effective or novel refinement strategies (targeting the extracted code block), MLE-STAR iteratively generates further plans through a planning agent . As shown in Figure 16,  takes the extracted code block and the previous attempts as input and proposes the next plan." 
> 
> 



### 3. Ensemble Phase

* **Ensemble Strategy Planner ()**
> "As shown in Figure 17, similar to ,  proposes an effective ensemble plan based on the history of previously attempted ensemble plans and their resulting performance as feedback." 
> 
> 


* **Ensembler Agent ()**
> "The proposed ensemble plan is implemented by . This agent takes the two final solutions which is generated in parallel by MLE-STAR, and the ensemble plan as input, and outputs the Python script, i.e., the merged code solution..." 
> 
> 



### 4. Robustness & Checkers

* **Debugging Agent ()**
> "If the execution of a Python script triggers an error, MLE-STAR employs a debugging module  to attempt correction using the above prompt (Figure 19)." 
> 
> 


* **Data Leakage Checker ()**
> "To mitigate the risk of introducing data leakage, MLE-STAR first extract the code block where preprocessing is done. This is achieved by using the above prompt in Figure 20, which takes the current solution script as input, and then generates (1) the code block and (2) whether the extracted code block has a risk of data leakage. If leakage is detected, the code block is corrected with the prompt in Figure 21, and MLE-STAR replaces the original code block to the corrected version." 
> 
> 


* **Data Usage Checker ()**
> "To ensure the utilization of all relevant provided data, MLE-STAR utilizes a data usage checker agent . This agent checks the initial solution with the task description, and revise the initial script using the prompt in Figure 22." 
> 
> 



### 5. Submission & Test (Appendix E)

* **Test Submission Agent ()**
> "In order to evaluate on MLE-bench Lite, one should create a submission file about prediction results on test samples with required format. To achieve this, MLE-STAR uses an agent , which takes the task description and the final solution as input, and outputs the code that incorporates loading test sample and creating a submission file. This is done by using a prompt in Figure 25." 
> 
> 


* **Subsampling Remover / Full Training Agent**
> "Removing subsampling. As shown in Figure 10, MLE-STAR uses the subset of training sample for faster refinement (since evaluating the solution candidate can take a lot of time). However, in order to get a better performance, when generating a submission file MLE-STAR removes such subsampling code. Specifically, this is done by first extracting the code block which performs subsampling (using prompt in Figure 26), and then modify the extracted code block to utilize all the provided samples, using prompt in Figure 27." 
> 
>
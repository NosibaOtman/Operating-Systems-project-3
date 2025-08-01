//
// Created by yousefak on 5/15/23.
//

#include "MapReduceFramework.h"
#include <unistd.h>
#include <pthread.h>
#include <algorithm>
#include <cstdio>
#include <atomic>
#include <semaphore.h>
#include <vector>
#include "Barrier.cpp"
#include <inttypes.h>

#define FIRST_THIRTY_ONE_BITS 2147483647u
#define MAP_PHASE 4611686018427387904lu
#define SHUFFLE_PHASE 9223372036854775808lu
#define REDUCE_PHASE 13835058055282163712lu

struct JobContext;

struct ThreadContext {
    int threadId;
    IntermediateVec * threadsDS;
    const InputVec * inputVec;
    OutputVec * outputVec;
    const MapReduceClient* client;
    bool joined;
    struct JobContext* jc;
};


struct JobContext{
    std::atomic<uint64_t>* atomicCounter;
    std::atomic<unsigned long>* shuffleCounter;
    std::atomic<unsigned long>* reduceCounter;
    pthread_mutex_t* getStateMutex;
    pthread_mutex_t* outputMutex;
    int numberOfThreads;
    size_t inputSize;
    ThreadContext* tc;
    pthread_t *threads;
    Barrier * barrier;
    sem_t* sem;
    std::vector<IntermediateVec*>* shuffleVec;
    stage_t stage;
    int sizeOfShuffledPairs;
    pthread_t *mainThread;
};

void map(ThreadContext *threadContext);
void reduce(ThreadContext *threadContext);
void shuffle(JobContext *jobContext);

unsigned long getTotalInterPairs(JobContext *pContext);

void waitForJob(JobHandle job) {
    auto* jobContext = (JobContext*)job;
    if (jobContext->tc->joined) {
        return;
    }
    int join_res = pthread_join(*jobContext->mainThread, NULL);
    if (join_res != 0) {
        printf("system error: failed to join thread\n");
        exit(1);
    }
    for (int i = 0; i < jobContext->numberOfThreads; i++) {
        join_res = pthread_join(jobContext->threads[i], NULL);
        if (join_res != 0) {
            printf("system error: failed to join thread\n");
            exit(1);
        }
    }
    jobContext->tc->joined = true;
}


/**
 *  this function gets a JobHandle and updates the state of the job into the
 *  given JobState struct.
 * @param job updates the state of it
 * @param state struct to update in
 */
void getJobState(JobHandle job, JobState* state)
{
    auto jobContext = (JobContext *) job;
    pthread_mutex_lock(jobContext->getStateMutex);
    unsigned int numerator;
    unsigned int denominator;
    state->stage = stage_t (*(jobContext->atomicCounter) >> 62u);
    if (state->stage == UNDEFINED_STAGE) {
        state->percentage = 0.0;
        state->stage = UNDEFINED_STAGE;
        pthread_mutex_unlock(jobContext->getStateMutex);
        return;
    } else if (state->stage == MAP_STAGE) {
        numerator =  ((*(jobContext->atomicCounter) - MAP_PHASE) >> 31u); // & FIRST_THIRTY_ONE_BITS;
        denominator = (jobContext->inputSize);
        state->percentage = 100 * ((float) numerator / (float) denominator);
        state->stage = MAP_STAGE;
        pthread_mutex_unlock(jobContext->getStateMutex);
        return;
    } else if (state->stage == SHUFFLE_STAGE) {
        if((jobContext->atomicCounter->load() & FIRST_THIRTY_ONE_BITS) == 0){
            state->percentage = 0.0;
            state->stage = SHUFFLE_STAGE;
            pthread_mutex_unlock(jobContext->getStateMutex);
            return;
        }else{
            numerator =  ((*(jobContext->atomicCounter) - SHUFFLE_PHASE) >> 31u); // & FIRST_THIRTY_ONE_BITS;
            denominator = (jobContext->atomicCounter->load() & FIRST_THIRTY_ONE_BITS);
            state->percentage =  100 * ((float) numerator / (float) denominator);
            state->stage = SHUFFLE_STAGE;
            pthread_mutex_unlock(jobContext->getStateMutex);
            return;
        }
    } else if (state->stage == REDUCE_STAGE) {
        numerator =  ((*(jobContext->atomicCounter) - REDUCE_PHASE) >> 31u); //& FIRST_THIRTY_ONE_BITS;
        denominator = jobContext->sizeOfShuffledPairs;;
        state->percentage = 100 * ((float) numerator / (float) denominator);
        state->stage = REDUCE_STAGE;
        pthread_mutex_unlock(jobContext->getStateMutex);
        return;
    }
}



JobContext* initializeJobHandler(const MapReduceClient &client, const InputVec &inputVec, OutputVec &outputVec, int multiThreadLevel){
    auto* jobContext = new JobContext();
    jobContext->atomicCounter = new std::atomic<uint64_t>(0);
    jobContext->reduceCounter = new std::atomic<unsigned long>(0);
    jobContext->shuffleCounter = new std::atomic<unsigned long>(0);
    jobContext->outputMutex =  new pthread_mutex_t;
    jobContext->getStateMutex = new pthread_mutex_t;
    pthread_mutex_init(jobContext->outputMutex, NULL);
    pthread_mutex_init(jobContext->getStateMutex, NULL);
    jobContext->barrier = new Barrier(multiThreadLevel + 1);
    jobContext->threads = new pthread_t[multiThreadLevel];
    jobContext->sem = new sem_t;
    jobContext->shuffleVec = new std::vector<IntermediateVec*>;
    jobContext->tc = new ThreadContext[multiThreadLevel];
    jobContext->mainThread = new pthread_t;
    jobContext->numberOfThreads = multiThreadLevel;
    jobContext->inputSize = inputVec.size();
    jobContext->sizeOfShuffledPairs = 0;
    jobContext->tc->joined = false;
    jobContext->stage = UNDEFINED_STAGE;
    if(sem_init(jobContext->sem, 1, 0) != 0){
        printf("system error: failed to init the semaphore\n");
        exit(1);
    }
    // initialize the threads context
    for(int j = 0; j < multiThreadLevel; j ++){
        jobContext->tc[j].threadId = j;
        jobContext->tc[j].threadsDS = new IntermediateVec;
        jobContext->tc[j].jc = jobContext;
        jobContext->tc[j].inputVec = &inputVec;
        jobContext->tc[j].outputVec = &outputVec;
        jobContext->tc[j].client = &client;
        jobContext->tc[j].joined = false;
    }
    return jobContext;
}

/**
 *  Releasing all resources of a job. You should prevent releasing resources
 *  before the job finished. After this function is called
 *  the job handle will be invalid.
 * @param job
 */
void closeJobHandle(JobHandle job) {
  auto* jobContext = (JobContext*)job;
  waitForJob(job);
  for (int i = 0; i < jobContext->numberOfThreads; i++) {
      jobContext->tc[i].threadsDS->clear();
      delete jobContext->tc[i].threadsDS;
    }

  if (sem_destroy(jobContext->sem) != 0) {
      printf("system error: failed to destroy the semaphore\n");
    }
  if (pthread_mutex_destroy(jobContext->outputMutex) != 0 || pthread_mutex_destroy(jobContext->getStateMutex) != 0) {
    printf("system error: failed to destroy the semaphore\n");
    }
    delete jobContext->outputMutex;
    delete jobContext->getStateMutex;
    delete jobContext->reduceCounter;
    delete jobContext->shuffleCounter;
    delete jobContext->atomicCounter;
    delete jobContext->barrier;
    delete[] jobContext->threads;
    delete jobContext->sem;
    delete[] jobContext->tc;
    delete jobContext->mainThread;
  // Delete the intermediate vectors
  for (auto vec : *(jobContext->shuffleVec)) {
      vec->clear();
      delete vec;
    }
  delete jobContext->shuffleVec;

  // Delete the job context itself
  delete jobContext;
}


/***
 * This function produces a (K2*, V2*) pair.
 * he function receives as input intermediary element (K2, V2) and context which
 * contains data structure of the thread that created the intermediary element. The function
 * saves the intermediary element in the context data structures. In addition, the function
 * updates the number of intermediary elements using atomic counter.
 * @param key,value to  produces a (K2*, V2*) pair.
 * @param context contains data structure of the thread that created the intermediary element.
 */
void emit2(K2 *key, V2 *value, void *context) {
    auto *thread_context = (IntermediateVec *) context;
    thread_context->push_back(IntermediatePair(key,value));
}


/**
 * This function produces a (K3*, V3*) pair.
 * The function receives as input intermediary element (K2, V2) and context which
 * contains data structure of the thread that created the intermediary element. The function
 * saves the intermediary element in the context data structures. In addition, the function updates the
 * number of output elements using atomic counter.
 * @param key,value yo produces a (K3*, V3*)
 * @param context contains data structure of the thread that created the intermediary element
 */
void emit3(K3 *key, V3 *value, void *context) {
    auto *job_context = (ThreadContext *) context;
    int lock_res = pthread_mutex_lock(job_context->jc->outputMutex);
    if(lock_res != 0){
        printf("system error: failed to lock the mutex\n");
        exit(1);
    }
    job_context->outputVec->push_back(OutputPair(key,value));
    int unlock_res = pthread_mutex_unlock(job_context->jc->outputMutex);
    if(unlock_res != 0){
        printf("system error: failed to unlock the mutex\n");
        exit(1);
    }
}

void * threadLifeCycle(void *j){
    auto* threadContext = (ThreadContext *) j;

    map(threadContext);

    std::sort(threadContext->threadsDS->begin(), threadContext->threadsDS->end(),[](IntermediatePair &p1,
                                                                                    IntermediatePair &p2){return (p2.first->operator<(*p1.first));});

    threadContext->jc->barrier->barrier();

    sem_wait(threadContext->jc->sem);

    reduce(threadContext);

    return j;
}

void map(ThreadContext *threadContext){
    unsigned long old_value = (*(threadContext->jc->atomicCounter))++ & FIRST_THIRTY_ONE_BITS;
//    printf("thread %d entered map with index : %lu\n", threadContext->threadId, old_value);
    while(old_value < threadContext->jc->inputSize){
//        printf("thread %d processed map with index : %lu\n", threadContext->threadId, old_value);
        threadContext->client->map(threadContext->inputVec->at(old_value).first,
                                   threadContext->inputVec->at(old_value).second,
                                   threadContext->threadsDS);
        (*(threadContext->jc->atomicCounter)) += (1L << 31);
        old_value = (*(threadContext->jc->atomicCounter))++ & FIRST_THIRTY_ONE_BITS;
    }
}

void reduce(ThreadContext *threadContext)
{
    unsigned long remainingVectors = (*threadContext->jc->atomicCounter)++ & FIRST_THIRTY_ONE_BITS;
//    printf("thread %d entered reduce with index : %lu\n", threadContext->threadId, remainingVectors);
    while(remainingVectors < threadContext->jc->sizeOfShuffledPairs){
//        printf("thread %d processed reduce with index : %lu\n", threadContext->threadId, remainingVectors);
        threadContext->client->reduce(threadContext->jc->shuffleVec->at(remainingVectors), threadContext);
        (*(threadContext->jc->atomicCounter)) += (1L << 31);
        remainingVectors = (*(threadContext->jc->atomicCounter))++ & FIRST_THIRTY_ONE_BITS;
    }
}


void* mainThread(void* j){
    auto* jobContext = (JobContext *) j;
    jobContext->barrier->barrier(); // wait for the other threads to finish mapping

    // shuffle phase : atomic counter holds in its first two bits the stage
    pthread_mutex_lock(jobContext->getStateMutex);
    *(jobContext->atomicCounter) = SHUFFLE_PHASE;
    pthread_mutex_unlock(jobContext->getStateMutex);

    shuffle(jobContext);

    jobContext->sizeOfShuffledPairs = jobContext->shuffleVec->size();

//    sem_post(jobContext->sem);

    // reduce phase
    pthread_mutex_lock(jobContext->getStateMutex);
    *(jobContext->atomicCounter) = REDUCE_PHASE;
    pthread_mutex_unlock(jobContext->getStateMutex);

    for (int i = 0; i < jobContext->numberOfThreads; ++i) {
        sem_post(jobContext->sem);
    }
    return nullptr;
}

void createThreads(JobContext* jobContext, int multiThreadLevel){
    if(pthread_create(jobContext->mainThread, nullptr, mainThread, jobContext) != 0){
        printf("system error: failed to create a thread.\n");
        exit(1);
    }
    for (int i = 0; i < multiThreadLevel; ++i) {
        if(pthread_create(jobContext->threads + i, nullptr, threadLifeCycle, jobContext->tc + i) != 0){
            printf("system error: failed to create a thread.\n");
            exit(1);
        }
    }
}

/**
 * This function starts running the MapReduce algorithm and returns a JobHandlethreads
 * @param client the implementation of MapReduceClient, (the task that the framework should run)
 * @param inputVec a vector of type std::vector<std::pair<K1*, V1*>>, the input elements.
 * @param outputVec a vector of type std::vector<std::pair<K3*, V3*>>, to which the output
                    elements will be added before returning. You can assume that outputVec is empty
 * @param multiThreadLevel he number of worker threads to be used for running the algorithm.
                            You will have to create threads using c function pthread_create.
                            You can assume multiThreadLevel argument is valid (greater or equal to 1).
 * @return JobHandle that will be used for monitoring the job.
 */
JobHandle
startMapReduceJob(const MapReduceClient &client, const InputVec &inputVec, OutputVec &outputVec, int multiThreadLevel) {

    // creating the JobHandle
    JobContext* jobContext = initializeJobHandler(client, inputVec, outputVec, multiThreadLevel);

    // start the map phase
    pthread_mutex_lock(jobContext->getStateMutex);
    *(jobContext->atomicCounter) = MAP_PHASE;
    pthread_mutex_unlock(jobContext->getStateMutex);

    createThreads(jobContext, multiThreadLevel);

    return (void *) jobContext;
}


/**
 * returns a pointer to a K2 element from some threadDS vector
 * @param pContext
 * @return pointer to K2 element
 */
K2* getMinPair(JobContext *pContext)
{
    K2 *p;
    int j = 0;
    int emptyVecs = 0;
    while(pContext->tc[j].threadsDS->empty()){
        if(emptyVecs == pContext->numberOfThreads - 1) {
            return nullptr;
        }
        j += 1%pContext->numberOfThreads;
        emptyVecs += 1;
    }
    p = pContext->tc[j].threadsDS->back().first;
    for(int i = 0; i < pContext->numberOfThreads; i ++){
        if(pContext->tc[i].threadsDS->empty()){
            continue;}else{
            if(*pContext->tc[i].threadsDS->back().first < *p){
                p = pContext->tc[i].threadsDS->back().first;
            }
        }
    }
    return p;
}

void shuffle(JobContext *jobContext){
    K2 * k = getMinPair(jobContext);
    *(jobContext->atomicCounter) += getTotalInterPairs(jobContext);
    IntermediateVec* currentVec;
    while(k != nullptr){
        currentVec = new IntermediateVec;
        jobContext->shuffleVec->push_back(currentVec);
        for(int i = 0; i < jobContext->numberOfThreads; i ++){
            while(!jobContext->tc[i].threadsDS->empty()){
                if(*jobContext->tc[i].threadsDS->back().first < *k || *k < *jobContext->tc[i].threadsDS->back().first){
                    break;
                }
                currentVec->push_back(jobContext->tc[i].threadsDS->back());
                *(jobContext->atomicCounter) += 1L << 31;
                k = currentVec->back().first;
                jobContext->tc[i].threadsDS->pop_back();
            }
        }
        k = getMinPair(jobContext);
    }
}

/**
 * calculates the total number of the Intermediate pairs in the threads
 * @param pContext
 * @return the total number of the Intermediate pairs in the threads
 */
unsigned long getTotalInterPairs(JobContext *pContext) {
    unsigned long k = 0;
    for(int i = 0; i < pContext->numberOfThreads; i ++){
        k += pContext->tc[i].threadsDS->size();
    }
    return k;
}

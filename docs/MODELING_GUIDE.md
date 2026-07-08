# Discrete Choice Modeling Guide

## Purpose

A discrete choice model estimates the probability that a decision-maker selects one option from a finite set of mutually exclusive alternatives. This repository focuses on the conditional logit / multinomial logit formulation because it is interpretable, fast to train, and well suited to price and offer optimization.

## General utility specification

For occasion `i` and alternative `j`, the utility is represented as:

`V_ij = X_ij beta + ASC_j + C_i gamma_j`

Where:

* `X_ij` are alternative-varying features such as price, discount, or quality score
* `ASC_j` are alternative-specific constants
* `C_i` are occasion or customer context terms such as market, segment, or season
* `beta` and `gamma_j` are parameters learned from historical choices

The model maps utility to choice probabilities through the softmax transformation over the available alternatives in each occasion.

## Data requirements

The training data should be in long format:

* one row per `occasion_id` and `alternative_id`
* exactly one chosen row per occasion
* all offered alternatives for an occasion included in the same choice set

## Typical customer use cases

* pricing optimization across products or bundles
* offer ranking and configuration
* marketing treatment selection
* retail assortment and private label substitution
* plan, tier, or package choice modeling

## Important modeling assumptions

* The basic multinomial logit assumes independence of irrelevant alternatives
* Optimization routines should usually stay within observed decision bounds
* Historical data often has missing exposure information, so availability assumptions need to be explicit
* Aggregate scoring at mean prices can introduce Jensen bias; individual-level scoring is preferred for baseline validation

## Practical guidance

* Start with a small interpretable feature set before adding interactions
* Always validate the choice-set construction before training
* Include an opt-out or outside option when it exists in the real decision process
* Compare actual versus predicted value at the individual level where possible
* Add business constraints before deploying optimized recommendations

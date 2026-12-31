#include <cmath>
#include <vector>
#include <fstream> 
#include <iostream>
#include <sstream>
#include <string>
#include <map>
#include <set>
#include "csvstream.hpp"

using namespace std;

class Classifier{
    public:
        Classifier()
            : posts(0), vocab_size(0)
        {}
        
        // REQUIRES: fin opens a valid csv file
        // MODIFIES: num_words, lables, num_label_words
        // EFFECTS:  prints label and training content and
        //           trains the model to interpret that 
        //           specific training content    
        void train(csvstream & fin)
        {
            // header data
            map<string, string> h_data;
            // put all unique words in here
            vector<set<string>> words;

            while(fin >> h_data)
            {
                lables.insert({h_data["tag"], 0});
                // put all post data with each tag and content
                p_data.push_back({h_data["tag"], h_data["content"]});
                posts++;
            }

            for(int i = 0; i < p_data.size(); ++i)
            { 
                lables[p_data.at(i).first]++;
                words.push_back(unique_words(p_data.at(i).second));
            }
            for(int i = 0; i < words.size(); ++i)
            {
                for(auto j = words.at(i).begin(); j != words.at(i).end(); ++j)
                {
                    auto [it, is_there] = num_words.insert({*j, 1});
                    if(!is_there)
                    {
                        it->second++;
                    }
                    auto [in, is] = num_label_words.insert({{p_data.at(i).first, *j}, 1});
                    if(!is)
                    {
                        in->second++;
                    }
                }
            }
            vocab_size = num_words.size();
        }
        // REQUIRES: data is not and empty vector
        // MODIFIES: cout
        // EFFECTS: prints comprehensive testing data to cout
        void print_training_data()
        {
            assert(p_data.size() != 0);
            cout << "training data:" << endl;
            for(int i = 0; i < p_data.size(); ++i)
            {
                cout << "  label = " << p_data.at(i).first <<
                        ", content = " << p_data.at(i).second << endl;
            }
            cout << "trained on " << posts << " examples" << endl;
            cout << "vocabulary size = " << vocab_size << endl << endl; 
            cout << "classes:" << endl;
            for(auto label = lables.begin(); label != lables.end(); ++label)
            {
                cout << "  " << label->first << ", " << label->second << " examples, "
                     << "log-prior = " << log_prior(label->first) << endl;
            }
            cout << "classifier parameters:" << endl;
            for(auto it = num_label_words.begin(); it != num_label_words.end(); ++it)
            {
                cout << "  " << it->first.first << ":" << it->first.second
                     << ", count = " << it->second << ", log-likelihood = "
                     << log_likelihood(it->first) << endl;
            }
            cout << endl;
        }
        // EFFECTS: returns the log_prior of the dataset
        double log_prior(const string &label)
        {
            double label_double = static_cast<double>(lables[label]);
            double ln = log(label_double/static_cast<double>(posts));
            return ln;
        }
        // EFFECTS: returns the log_likelihood of a word
        double log_likelihood(const pair<string, string> &cw)
        {
            double label_double = static_cast<double>(num_label_words[cw]);
            double ln = log(label_double/static_cast<double>(lables[cw.first]));
            return ln;
        }
        // REQUIRES: fin opens a valid csv file && posts != 0
        // EFFECTS:  utlizes training data attempt to classify
        //           piazza posts
        void test(csvstream & fin)
        {
            assert(posts != 0);
            map<string, string> h_data;
            int correct_posts = 0;
            int tested_posts = 0;
            string predicted_tag;
            cout << "trained on " << posts << " examples" << endl << endl;
            cout << "test data:" << endl;
            while(fin >> h_data)
            {
                predicted_tag = predicted(h_data["content"]).first;
                cout << "  correct = " << h_data["tag"] << ", predicted = " 
                     << predicted_tag << ", log-probability" 
                     << " score = " << predicted(h_data["content"]).second << endl; 
                cout << "  content = " << h_data["content"] << endl;
                cout << endl;
                if(predicted_tag == h_data["tag"])
                {
                    correct_posts++;
                }
                tested_posts++;
            }
            cout << "performance: " << correct_posts << " / " 
                 << tested_posts << " posts predicted correctly" << endl;
        }
        // REQUIRES: tag is in the training dataset
        // MODIFIES: num_words
        // EFFECTS:  returns a pair of the predicted label
        //           based on the training set and the log
        //           probability 
        
        pair<string, double> predicted(const string &content)
        {
            set<string> split = unique_words(content);
            double log_probability = 0;
            vector<pair<string, double>> max;
            int max_it = 0;

            for(auto tag = lables.begin(); tag != lables.end(); ++tag)
            {
                log_probability = log_prior(tag->first);
                for(auto it = split.begin(); it != split.end(); ++it)
                {
                    if(num_words[*it] == 0)
                    {
                        log_probability += log(1.0/static_cast<double>(posts));
                    }else if(num_label_words[{tag->first, *it}] == 0)
                    {
                        log_probability += log(static_cast<double>(num_words[*it])/posts);
                    }else
                    {
                        log_probability += log_likelihood({tag->first, *it});
                    }
                }
                max.push_back({tag->first, log_probability});
            }
            for(int i = 0; i < max.size(); ++i)
            {
                if(max.at(max_it).second < max.at(i).second)
                {
                    max_it = i;
                }
            }
            return max.at(max_it);
        } 
    private:
        int posts;
        int vocab_size;

        /* TRAINING DATA */

        // store all words and the number of posts they occur in
        map<string, int> num_words;
        // store all lables and frequency of use
        map<string, int> lables;
        // store number of posts that contain label c and word w
        map<pair<string, string>, int> num_label_words;
        // post data
        vector<pair<string, string>> p_data;

        // EFFECTS: Return a set of unique whitespace delimited words
        set<string> unique_words(const string &str) {
            istringstream source(str);
            set<string> words;
            string word;
            while (source >> word) {
                words.insert(word);
            }
            return words;
        }

};

int main(int argc, char* argv[])
{
    cout.precision(3);
    if(!(argc > 1 && argc < 4))
    {
        cout << "Usage: classifier.exe TRAIN_FILE [TEST_FILE]" << endl;
        return 1;
    }
    Classifier classify;
    try
    {
        csvstream fin(argv[1]);
        classify.train(fin);
    }catch(const csvstream_exception &e)
    {
        cout << "Error opening file: " << argv[1] << endl;
        return 2;
    }

    
    if(argc == 2)
    {
        classify.print_training_data();
    }
    if(argc == 3)
    {
        try{
            csvstream test_in(argv[2]);
            classify.test(test_in);
        }
        catch(const csvstream_exception &e)
        {
            cout << "Error opening file: " << argv[2] << endl;
            return 3;
        }
    }
    
}
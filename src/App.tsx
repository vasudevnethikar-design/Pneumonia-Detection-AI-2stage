import { useState, useRef } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import { 
  Upload, 
  FileText, 
  Activity, 
  ShieldCheck, 
  AlertCircle, 
  CheckCircle2, 
  ChevronRight, 
  Info, 
  Code2, 
  BrainCircuit,
  Microscope,
  Stethoscope,
  X,
  Loader2
} from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle, CardFooter } from '@/components/ui/card';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Badge } from '@/components/ui/badge';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Separator } from '@/components/ui/separator';
import { classifyImage, detectPneumonia, Stage1Result, Stage2Result } from '@/src/lib/gemini.ts';
import ReactMarkdown from 'react-markdown';

export default function App() {
  const [image, setImage] = useState<string | null>(null);
  const [mimeType, setMimeType] = useState<string>('');
  const [isProcessing, setIsProcessing] = useState(false);
  const [currentStage, setCurrentStage] = useState<1 | 2 | null>(null);
  const [stage1Result, setStage1Result] = useState<Stage1Result | null>(null);
  const [stage2Result, setStage2Result] = useState<Stage2Result | null>(null);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = (event) => {
        setImage(event.target?.result as string);
        setMimeType(file.type);
        resetResults();
      };
      reader.readAsDataURL(file);
    }
  };

  const resetResults = () => {
    setStage1Result(null);
    setStage2Result(null);
    setError(null);
    setCurrentStage(null);
  };

  const runAnalysis = async () => {
    if (!image) return;
    
    setIsProcessing(true);
    setError(null);
    const base64Data = image.split(',')[1];

    try {
      // Stage 1: Classification
      setCurrentStage(1);
      const s1 = await classifyImage(base64Data, mimeType);
      setStage1Result(s1);

      if (s1.classification === 'chest_xray') {
        // Stage 2: Detection
        setCurrentStage(2);
        const s2 = await detectPneumonia(base64Data, mimeType);
        setStage2Result(s2);
      } else {
        setError("Invalid Image: The uploaded image is not a chest X-ray. Stage 2 analysis aborted.");
      }
    } catch (err) {
      console.error(err);
      setError("An error occurred during AI analysis. Please try again.");
    } finally {
      setIsProcessing(false);
      setCurrentStage(null);
    }
  };

  const trainingDocs = `
# PneumoScan AI: Technical Architecture

This project implements a **2-Stage Convolutional Neural Network (CNN)** pipeline for robust medical diagnosis.

## 1. Pipeline Overview
- **Stage 1 (Gatekeeper):** A 3-class classifier (Chest X-Ray, Other X-Ray, Non-X-Ray) that ensures only valid lung scans enter the diagnostic stage.
- **Stage 2 (Diagnostic):** A binary classifier (Normal vs. Pneumonia) that performs the final diagnosis on validated chest X-rays.

## 2. Model Architecture
Both stages utilize **Transfer Learning** with a **MobileNetV2** backbone pretrained on ImageNet. 
- **Input Size:** 224x224x3
- **Global Average Pooling:** Reduces spatial dimensions.
- **Dense Layers:** 128 units with ReLU activation.
- **Dropout:** 0.2 rate for regularization.
- **Output:** Softmax (Stage 1) or Sigmoid (Stage 2).

## 3. Training Strategy
- **Data Augmentation:** Rotation, shifts, zooms, and horizontal flips to improve generalization.
- **Loss Functions:** Categorical Crossentropy (Stage 1) and Binary Crossentropy (Stage 2).
- **Optimizer:** Adam with a learning rate of 0.001.

## 4. Evaluation Metrics
- **Accuracy:** Overall correctness.
- **Confusion Matrix:** Essential for medical tasks to track False Negatives (missing pneumonia).
- **Precision/Recall:** Balanced view of model performance.
`;

  return (
    <div className="min-h-screen flex flex-col lg:flex-row">
      {/* Sidebar */}
      <aside className="w-full lg:w-64 bg-slate-900 text-white p-6 flex flex-col gap-8">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-brand-500 rounded-lg">
            <Activity className="w-6 h-6 text-white" />
          </div>
          <h1 className="text-xl font-bold tracking-tight">PneumoScan AI</h1>
        </div>

        <nav className="flex flex-col gap-2">
          <div className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-2">Main</div>
          <Button variant="ghost" className="justify-start gap-3 hover:bg-slate-800 text-slate-300 hover:text-white">
            <Microscope className="w-4 h-4" /> Scan Image
          </Button>
          <Button variant="ghost" className="justify-start gap-3 hover:bg-slate-800 text-slate-300 hover:text-white">
            <BrainCircuit className="w-4 h-4" /> AI Models
          </Button>
          <Separator className="my-4 bg-slate-800" />
          <div className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-2">Resources</div>
          <Button variant="ghost" className="justify-start gap-3 hover:bg-slate-800 text-slate-300 hover:text-white">
            <FileText className="w-4 h-4" /> Documentation
          </Button>
          <Button variant="ghost" className="justify-start gap-3 hover:bg-slate-800 text-slate-300 hover:text-white">
            <Info className="w-4 h-4" /> About System
          </Button>
        </nav>

        <div className="mt-auto p-4 bg-slate-800/50 rounded-xl border border-slate-700">
          <div className="text-xs text-slate-400 mb-1">System Status</div>
          <div className="flex items-center gap-2">
            <div className="w-2 h-2 bg-green-500 rounded-full animate-pulse" />
            <span className="text-sm font-medium">AI Core Active</span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 p-6 lg:p-10 overflow-y-auto">
        <Tabs defaultValue="scan" className="w-full max-w-5xl mx-auto">
          <div className="flex items-center justify-between mb-8">
            <div>
              <h2 className="text-3xl font-bold tracking-tight">Diagnostic Workspace</h2>
              <p className="text-slate-500">Upload and analyze chest X-rays using our 2-stage AI pipeline.</p>
            </div>
            <TabsList className="bg-slate-100">
              <TabsTrigger value="scan">Scan</TabsTrigger>
              <TabsTrigger value="docs">Technical Docs</TabsTrigger>
              <TabsTrigger value="about">About</TabsTrigger>
            </TabsList>
          </div>

          <TabsContent value="scan" className="space-y-8">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
              {/* Left Column: Upload */}
              <div className="space-y-6">
                <Card className="glass-card overflow-hidden">
                  <CardHeader>
                    <CardTitle className="text-lg flex items-center gap-2">
                      <Upload className="w-5 h-5 text-brand-500" />
                      Image Upload
                    </CardTitle>
                    <CardDescription>Upload a Chest X-Ray for automated analysis.</CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div 
                      onClick={() => fileInputRef.current?.click()}
                      className={`
                        relative border-2 border-dashed rounded-2xl p-8 transition-all cursor-pointer
                        flex flex-col items-center justify-center gap-4
                        ${image ? 'border-brand-500 bg-brand-50/50' : 'border-slate-200 hover:border-brand-400 hover:bg-slate-50'}
                      `}
                    >
                      <input 
                        type="file" 
                        ref={fileInputRef} 
                        onChange={handleFileUpload} 
                        className="hidden" 
                        accept="image/*"
                      />
                      
                      {image ? (
                        <div className="relative w-full aspect-square max-w-[300px] rounded-lg overflow-hidden shadow-lg">
                          <img src={image} alt="Uploaded" className="w-full h-full object-cover" referrerPolicy="no-referrer" />
                          <button 
                            onClick={(e) => { e.stopPropagation(); setImage(null); resetResults(); }}
                            className="absolute top-2 right-2 p-1.5 bg-black/50 text-white rounded-full hover:bg-black/70 transition-colors"
                          >
                            <X className="w-4 h-4" />
                          </button>
                        </div>
                      ) : (
                        <>
                          <div className="p-4 bg-slate-100 rounded-full">
                            <Upload className="w-8 h-8 text-slate-400" />
                          </div>
                          <div className="text-center">
                            <p className="font-medium">Click or drag to upload</p>
                            <p className="text-sm text-slate-500">Supports JPG, PNG (Max 10MB)</p>
                          </div>
                        </>
                      )}
                    </div>
                  </CardContent>
                  <CardFooter>
                    <Button 
                      onClick={runAnalysis} 
                      disabled={!image || isProcessing} 
                      className="w-full bg-brand-600 hover:bg-brand-700 h-12 text-lg font-semibold"
                    >
                      {isProcessing ? (
                        <>
                          <Loader2 className="w-5 h-5 mr-2 animate-spin" />
                          Processing Stage {currentStage}...
                        </>
                      ) : (
                        <>
                          <Activity className="w-5 h-5 mr-2" />
                          Run AI Analysis
                        </>
                      )}
                    </Button>
                  </CardFooter>
                </Card>

                {error && (
                  <Alert variant="destructive" className="bg-red-50 border-red-200">
                    <AlertCircle className="h-4 w-4" />
                    <AlertTitle>Analysis Blocked</AlertTitle>
                    <AlertDescription>{error}</AlertDescription>
                  </Alert>
                )}
              </div>

              {/* Right Column: Results */}
              <div className="space-y-6">
                <AnimatePresence mode="wait">
                  {!stage1Result && !isProcessing && (
                    <motion.div
                      initial={{ opacity: 0, y: 20 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, y: -20 }}
                    >
                      <Card className="border-slate-200 bg-slate-50/50 border-dashed">
                        <CardContent className="p-12 flex flex-col items-center justify-center text-center gap-4">
                          <div className="p-4 bg-white rounded-full shadow-sm">
                            <Stethoscope className="w-10 h-10 text-slate-300" />
                          </div>
                          <div>
                            <p className="font-medium text-slate-600">Awaiting Analysis</p>
                            <p className="text-sm text-slate-400">Upload an image to start the 2-stage detection process.</p>
                          </div>
                        </CardContent>
                      </Card>
                    </motion.div>
                  )}

                  {(stage1Result || isProcessing) && (
                    <div className="space-y-6">
                      {/* Stage 1 Result */}
                      <motion.div
                        initial={{ opacity: 0, x: 20 }}
                        animate={{ opacity: 1, x: 0 }}
                        transition={{ delay: 0.1 }}
                      >
                        <Card className={`glass-card ${stage1Result?.classification === 'chest_xray' ? 'border-green-200' : ''}`}>
                          <CardHeader className="pb-2">
                            <div className="flex items-center justify-between">
                              <Badge variant="outline" className="bg-slate-100">Stage 1: Classification</Badge>
                              {stage1Result && (
                                <div className="flex items-center gap-1 text-xs font-medium text-slate-500">
                                  Confidence: {(stage1Result.confidence * 100).toFixed(1)}%
                                </div>
                              )}
                            </div>
                            <CardTitle className="text-lg mt-2 flex items-center gap-2">
                              {stage1Result?.classification === 'chest_xray' ? (
                                <CheckCircle2 className="w-5 h-5 text-green-500" />
                              ) : stage1Result ? (
                                <AlertCircle className="w-5 h-5 text-amber-500" />
                              ) : (
                                <Loader2 className="w-5 h-5 animate-spin text-brand-500" />
                              )}
                              {stage1Result ? (
                                stage1Result.classification === 'chest_xray' ? 'Chest X-Ray Validated' : 
                                stage1Result.classification === 'other_xray' ? 'Other X-Ray Detected' : 'Non-Medical Image'
                              ) : 'Analyzing Image Type...'}
                            </CardTitle>
                          </CardHeader>
                          <CardContent>
                            {stage1Result && (
                              <p className="text-sm text-slate-600 italic">"{stage1Result.reasoning}"</p>
                            )}
                            <div className="mt-4 h-2 bg-slate-100 rounded-full overflow-hidden">
                              <motion.div 
                                initial={{ width: 0 }}
                                animate={{ width: stage1Result ? `${stage1Result.confidence * 100}%` : '30%' }}
                                className={`h-full ${stage1Result?.classification === 'chest_xray' ? 'bg-green-500' : 'bg-brand-500'}`}
                              />
                            </div>
                          </CardContent>
                        </Card>
                      </motion.div>

                      {/* Stage 2 Result */}
                      {(stage2Result || (isProcessing && currentStage === 2)) && (
                        <motion.div
                          initial={{ opacity: 0, x: 20 }}
                          animate={{ opacity: 1, x: 0 }}
                          transition={{ delay: 0.3 }}
                        >
                          <Card className={`glass-card ${stage2Result?.diagnosis === 'pneumonia' ? 'border-red-200 bg-red-50/30' : stage2Result ? 'border-green-200 bg-green-50/30' : ''}`}>
                            <CardHeader className="pb-2">
                              <div className="flex items-center justify-between">
                                <Badge variant="outline" className="bg-slate-100">Stage 2: Diagnosis</Badge>
                                {stage2Result && (
                                  <div className="flex items-center gap-1 text-xs font-medium text-slate-500">
                                    Confidence: {(stage2Result.confidence * 100).toFixed(1)}%
                                  </div>
                                )}
                              </div>
                              <CardTitle className="text-lg mt-2 flex items-center gap-2">
                                {stage2Result?.diagnosis === 'pneumonia' ? (
                                  <AlertCircle className="w-5 h-5 text-red-500" />
                                ) : stage2Result ? (
                                  <ShieldCheck className="w-5 h-5 text-green-500" />
                                ) : (
                                  <Loader2 className="w-5 h-5 animate-spin text-brand-500" />
                                )}
                                {stage2Result ? (
                                  stage2Result.diagnosis === 'pneumonia' ? 'Pneumonia Detected' : 'Normal Lung Scan'
                                ) : 'Detecting Abnormalities...'}
                              </CardTitle>
                            </CardHeader>
                            <CardContent className="space-y-4">
                              {stage2Result && (
                                <>
                                  <div className="p-3 bg-white/50 rounded-lg border border-slate-200 text-sm text-slate-700">
                                    <span className="font-bold block mb-1">Radiologist Findings:</span>
                                    {stage2Result.findings}
                                  </div>
                                  <div className="flex items-center justify-between">
                                    <span className="text-sm font-medium text-slate-500">Severity Level:</span>
                                    <Badge 
                                      className={
                                        stage2Result.severity === 'high' ? 'bg-red-500' :
                                        stage2Result.severity === 'moderate' ? 'bg-amber-500' :
                                        stage2Result.severity === 'low' ? 'bg-blue-500' : 'bg-green-500'
                                      }
                                    >
                                      {stage2Result.severity.toUpperCase()}
                                    </Badge>
                                  </div>
                                </>
                              )}
                              <div className="h-2 bg-slate-100 rounded-full overflow-hidden">
                                <motion.div 
                                  initial={{ width: 0 }}
                                  animate={{ width: stage2Result ? `${stage2Result.confidence * 100}%` : '20%' }}
                                  className={`h-full ${stage2Result?.diagnosis === 'pneumonia' ? 'bg-red-500' : 'bg-green-500'}`}
                                />
                              </div>
                            </CardContent>
                          </Card>
                        </motion.div>
                      )}
                    </div>
                  )}
                </AnimatePresence>
              </div>
            </div>
          </TabsContent>

          <TabsContent value="docs">
            <Card className="glass-card">
              <CardContent className="p-8">
                <div className="prose prose-slate max-w-none">
                  <ReactMarkdown>{trainingDocs}</ReactMarkdown>
                </div>
                
                <Separator className="my-8" />
                
                <div className="space-y-4">
                  <h3 className="text-xl font-bold flex items-center gap-2">
                    <Code2 className="w-5 h-5 text-brand-500" />
                    Python Training Scripts
                  </h3>
                  <p className="text-slate-500 text-sm">The following scripts are available in the <code>/training</code> directory for local model development.</p>
                  
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {[
                      { name: 'data_setup.py', desc: 'Creates the 2-stage dataset folder structure.' },
                      { name: 'model.py', desc: 'Defines the Transfer Learning architecture.' },
                      { name: 'train.py', desc: 'The training loop with data augmentation.' },
                      { name: 'predict.py', desc: 'Inference class for the 2-stage pipeline.' },
                    ].map((file) => (
                      <div key={file.name} className="p-4 bg-slate-50 rounded-xl border border-slate-200 flex items-center justify-between">
                        <div>
                          <div className="font-mono text-sm font-bold text-brand-700">{file.name}</div>
                          <div className="text-xs text-slate-500">{file.desc}</div>
                        </div>
                        <ChevronRight className="w-4 h-4 text-slate-400" />
                      </div>
                    ))}
                  </div>
                </div>
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="about">
            <Card className="glass-card">
              <CardHeader>
                <CardTitle>About the 2-Stage System</CardTitle>
                <CardDescription>Why we use a multi-stage approach for medical AI.</CardDescription>
              </CardHeader>
              <CardContent className="space-y-6">
                <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                  <div className="p-6 bg-brand-50 rounded-2xl border border-brand-100">
                    <ShieldCheck className="w-8 h-8 text-brand-600 mb-4" />
                    <h4 className="font-bold mb-2">Safety First</h4>
                    <p className="text-sm text-slate-600">Stage 1 prevents non-lung images from being misdiagnosed, reducing false positives.</p>
                  </div>
                  <div className="p-6 bg-green-50 rounded-2xl border border-green-100">
                    <BrainCircuit className="w-8 h-8 text-green-600 mb-4" />
                    <h4 className="font-bold mb-2">Specialized AI</h4>
                    <p className="text-sm text-slate-600">Each stage is optimized for a specific task, leading to higher overall precision.</p>
                  </div>
                  <div className="p-6 bg-amber-50 rounded-2xl border border-amber-100">
                    <Activity className="w-8 h-8 text-amber-600 mb-4" />
                    <h4 className="font-bold mb-2">Confidence Filtering</h4>
                    <p className="text-sm text-slate-600">The system flags low-confidence results for human review by a radiologist.</p>
                  </div>
                </div>

                <div className="p-6 bg-slate-900 text-white rounded-2xl">
                  <h4 className="font-bold mb-4 flex items-center gap-2">
                    <Info className="w-5 h-5 text-brand-400" />
                    Medical Disclaimer
                  </h4>
                  <p className="text-sm text-slate-300 leading-relaxed">
                    This AI system is a diagnostic aid and should not be used as a primary source for medical decisions. 
                    All results must be verified by a qualified medical professional. The confidence scores represent 
                    statistical probability based on training data and do not guarantee clinical accuracy.
                  </p>
                </div>
              </CardContent>
            </Card>
          </TabsContent>
        </Tabs>
      </main>
    </div>
  );
}

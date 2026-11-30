#include <fstream>
#include <iostream>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <QJsonDocument>
#include <QJsonArray>
#include <QJsonObject>
#include <QFile>
#include <QSettings>
#include <QTemporaryDir>
#include "graspit/graspitCore.h"
#include "graspit/world.h"
#include "graspit/robot.h"
#include "graspit/body.h"
#include "graspit/kinematicChain.h"
#include "graspit/grasp.h"
#include "graspit/quality/qualEpsilon.h"
#include "graspit/EGPlanner/searchState.h"
#include "graspit/EGPlanner/searchStateImpl.h"
#include "graspit/EGPlanner/simAnnPlanner.h"
class BatchPlanner: public SimAnnPlanner {
 public: BatchPlanner(Hand*h):SimAnnPlanner(h){} void step(){mainLoop();}
};
QJsonArray transform(const transf&t){
 QJsonArray a;auto p=t.translation();auto q=t.rotation();a.append(p.x());a.append(p.y());a.append(p.z());
 a.append(q.w());a.append(q.x());a.append(q.y());a.append(q.z());return a;
}
int main(int argc,char**argv){
 if(argc<5){std::cerr<<"model object starts output [steps] [seed]\n";return 2;}
 QTemporaryDir isolatedSettings;
 const char *requestedFriction=std::getenv("GRASPIT_CONTACT_FRICTION");
 if(requestedFriction){
  QSettings::setPath(QSettings::NativeFormat,QSettings::UserScope,isolatedSettings.path());
  QSettings settings("graspit","graspit");
  settings.setValue("/GraspIt/World/cof55",atof(requestedFriction));
  settings.setValue("/GraspIt/World/kcof55",atof(requestedFriction));settings.sync();
 }
 char coreName[]="ability_graspit_batch",flag[]="--headless";char*coreArgs[]={coreName,flag,nullptr};
 GraspitCore*core=new GraspitCore(2,coreArgs);if(core->terminalFailure())return 3;
 World*w=core->getWorld();
 std::cout<<"ACTUAL_RUBBER_FRICTION "<<w->getCOF(5,5)<<" "<<w->getKCOF(5,5)<<std::endl;
 if(requestedFriction && std::abs(w->getCOF(5,5)-atof(requestedFriction))>1.e-9)return 8;
 Hand*hand=dynamic_cast<Hand*>(w->importRobot(QString(argv[1])));
 if(!hand){std::cerr<<"Ability model load failed\n";return 4;}
 GraspableBody*object=nullptr;
 if(std::string(argv[2])!="fk"){
  object=dynamic_cast<GraspableBody*>(w->importBody("GraspableBody",QString(argv[2])));
  if(!object)return 5;hand->getGrasp()->setObject(object);
 }
 QFile f(argv[3]);if(!f.open(QIODevice::ReadOnly))return 6;
 auto starts=QJsonDocument::fromJson(f.readAll()).array();QJsonArray results;
 int steps=argc>5?atoi(argv[5]):6000;int seed=argc>6?atoi(argv[6]):71;
 std::string energyType=argc>7?argv[7]:"CONTACT_ENERGY";
 for(int i=0;i<starts.size();i++){
  auto row=starts[i].toObject();auto p=row["pose"].toArray(),motors=row["motors"].toArray();std::vector<double> q(hand->getNumDOF());
  for(int k=0;k<int(q.size());k++)q[k]=motors[k].toDouble();
  transf T(Quaternion(p[3].toDouble(),p[4].toDouble(),p[5].toDouble(),p[6].toDouble()),vec3(p[0].toDouble(),p[1].toDouble(),p[2].toDouble()));
  hand->setTran(T);hand->forceDOFVals(q.data());
  if(!object){
   QJsonArray links;for(int c=0;c<hand->getNumChains();c++)for(int l=0;l<hand->getChain(c)->getNumLinks();l++)links.append(transform(hand->getChain(c)->getLink(l)->getTran()));
   QJsonObject result;result["links"]=links;result["palm"]=transform(hand->getBase()->getTran());results.append(result);continue;
  }
  if(steps==0){
   hand->autoGrasp(false,1.0);w->findAllContacts();hand->getGrasp()->collectContacts();
   QJsonObject result;result["pose"]=transform(hand->getTran());hand->getDOFVals(q.data());QJsonArray closed;for(double value:q)closed.append(value);result["motors"]=closed;
   result["actual_contacts"]=hand->getGrasp()->getNumContacts();
   QFile saved(QString(argv[4])+".candidate");saved.open(QIODevice::WriteOnly);saved.write(QJsonDocument(QJsonArray{result}).toJson());saved.close();
   QualEpsilon quality(hand->getGrasp(),"epsilon","L1 Norm");hand->getGrasp()->update();result["epsilon"]=quality.evaluate();
   results.append(result);continue;
  }
  srand(seed+i);BatchPlanner planner(hand);planner.setRenderType(RENDER_NEVER);planner.setEnergyType(energyType);planner.setContactType(CONTACT_PRESET);planner.setMaxSteps(steps);
  GraspPlanningState state(hand);state.setObject(object);state.setPositionType(SPACE_AXIS_ANGLE);state.setPostureType(POSE_DOF);state.setRefTran(object->getTran());state.saveCurrentHandState();
  planner.setModelState(&state);if(!planner.resetPlanner())return 7;
  // resetPlanner() calls the release's wall-clock srand(). Override afterward.
  srand(seed+i);
  const char *cpuBudgetText=std::getenv("GRASPIT_CPU_SECONDS");
  double cpuBudget=cpuBudgetText?atof(cpuBudgetText):0.;
  std::clock_t cpuStarted=std::clock();int actualSteps=0;
  for(int s=0;s<steps;s++){
   planner.step();actualSteps=s+1;
   if(cpuBudget>0 && double(std::clock()-cpuStarted)/CLOCKS_PER_SEC>=cpuBudget)break;
  }
  QJsonObject result;bool success=planner.getListSize()>0;result["synthesis_valid"]=success;
  result["seed"]=seed+i;result["steps"]=actualSteps;result["requested_steps"]=steps;result["cpu_budget_seconds"]=cpuBudget;result["search_cpu_seconds"]=double(std::clock()-cpuStarted)/CLOCKS_PER_SEC;
  result["energy_type"]=QString::fromStdString(energyType);
  double energy=1.e8,epsilon=-1;
  if(success){
   const auto*best=planner.getGrasp(0);best->execute(hand);energy=best->getEnergy();
   // Guided autograsp evaluates a preshape after native finger closure.
   // Export that same closed posture, not only the searched preshape.
   QString preshape;
   QTextStream preshapeStream(&preshape);
   preshapeStream.setRealNumberPrecision(17);
   hand->writeDOFVals(preshapeStream);
   preshapeStream.flush();
   result["preshape"]=preshape;
   if(energyType!="CONTACT_ENERGY")hand->autoGrasp(false,1.0);
   // Preserve the planner's completed output before optional legacy Qhull
   // quality computation, which can fail on degenerate wrench hulls.
   hand->getDOFVals(q.data());QJsonArray savedQ;for(double value:q)savedQ.append(value);
   QString fullPosture;
   QTextStream stream(&fullPosture);
   stream.setRealNumberPrecision(17);
   hand->writeDOFVals(stream);
   stream.flush();
   result["full_posture"]=fullPosture;
   QJsonObject candidate=result;candidate["pose"]=transform(hand->getTran());candidate["motors"]=savedQ;candidate["energy"]=energy;candidate["epsilon"]=-1;candidate["quality_status"]="unavailable";
   QFile saved(QString(argv[4])+".candidate");saved.open(QIODevice::WriteOnly);saved.write(QJsonDocument(QJsonArray{candidate}).toJson());saved.close();
   w->findAllContacts();hand->getGrasp()->collectContacts();QualEpsilon quality(hand->getGrasp(),"epsilon","L1 Norm");hand->getGrasp()->update();epsilon=quality.evaluate();
  }
  hand->getDOFVals(q.data());QJsonArray outputQ;for(double value:q)outputQ.append(value);
  result["pose"]=transform(hand->getTran());result["motors"]=outputQ;result["energy"]=energy;result["epsilon"]=epsilon;results.append(result);
  QFile out(argv[4]);out.open(QIODevice::WriteOnly);out.write(QJsonDocument(results).toJson());out.close();
  std::cout<<"GRASPIT RESULT "<<i+1<<"/"<<starts.size()<<" valid "<<success<<" energy "<<energy<<" epsilon "<<epsilon<<std::endl;
 }
 QFile out(argv[4]);out.open(QIODevice::WriteOnly);out.write(QJsonDocument(results).toJson());out.close();
 // No Qt main loop was started; process teardown avoids old GUI destructors.
 std::cout.flush();std::_Exit(0);
}

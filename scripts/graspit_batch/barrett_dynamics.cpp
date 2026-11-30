// Offline trajectory from the released Barrett model and native GraspIt solver.
// GraspIt uses grams, millimetres and seconds. The solver returns contact forces in N.
#include <cmath>
#include <fstream>
#include <map>
#include <vector>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSettings>
#include <QTemporaryDir>
#include <QTextStream>
#include "graspit/body.h"
#include "graspit/contact/contact.h"
#include "graspit/dof.h"
#include "graspit/dynamics/dynamicsEngine.h"
#include "graspit/graspitCore.h"
#include "graspit/kinematicChain.h"
#include "graspit/robot.h"
#include "graspit/world.h"

static transf pose(const QJsonArray &a) {
  return transf(Quaternion(a[3].toDouble(),a[4].toDouble(),a[5].toDouble(),a[6].toDouble()),
                vec3(a[0].toDouble(),a[1].toDouble(),a[2].toDouble()));
}
static QJsonArray encode(const transf &t) {
  const auto &v=t.translation(); const auto &q=t.rotation();
  return {v.x(),v.y(),v.z(),q.w(),q.x(),q.y(),q.z()};
}
static QJsonArray linkPoses(Hand *h) {
  QJsonArray a;
  for(int c=0;c<h->getNumChains();++c)
    for(int l=0;l<h->getChain(c)->getNumLinks();++l)
      a.append(encode(h->getChain(c)->getLink(l)->getTran()));
  return a;
}
static double contact(GraspableBody *o) {
  std::map<Body*,vec3> vectors;
  for(Contact *c:o->getContacts()) {
    Body *b=c->getBody2();
    if(!vectors.count(b)) vectors[b]=vec3::Zero();
    vectors[b]+=c->getNormal()*std::abs(c->getDynamicContactWrench()[2]);
  }
  double f=0.; for(const auto &it:vectors) f+=it.second.norm();
  return f;
}
int main(int argc,char **argv) {
  if(argc!=5)return 2;
  QFile input(argv[3]);if(!input.open(QIODevice::ReadOnly))return 3;
  const auto job=QJsonDocument::fromJson(input.readAll()).object();
  const bool load=job["load"].toBool(),control=job["control"].toBool();
  QTemporaryDir settingsDir;
  QSettings::setPath(QSettings::NativeFormat,QSettings::UserScope,settingsDir.path());
  QSettings settings("graspit","graspit");
  // All Barrett link materials use the shared benchmark coefficient against rubber (5).
  for(int i=0;i<7;++i)for(int j=0;j<7;++j)if(i==5||j==5)
    for(auto key:{"cof","kcof"})settings.setValue(QString("/GraspIt/World/%1%2%3").arg(key).arg(i).arg(j),.8);
  settings.setValue("/GraspIt/World/dynamicsTimeStep",0.001);
  settings.sync();
  char name[]="barrett_dynamics", flag[]="--headless";char *args[]={name,flag,nullptr};
  GraspitCore core(2,args);if(core.terminalFailure())return 4;
  auto w=core.getWorld();
  auto h=dynamic_cast<Hand*>(w->importRobot(argv[1]));
  auto o=dynamic_cast<GraspableBody*>(w->importBody("GraspableBody",argv[2]));
  if(!h||!o||std::abs(o->getMass()*.001-job["mass"].toDouble())>1e-5)return 5;
  h->setTran(pose(job["hand"].toArray()));o->setTran(pose(job["object"].toArray()));
  auto full=job["full_posture"].toString();QTextStream in(&full,QIODevice::ReadOnly);h->readDOFVals(in);
  if(load){
    auto links=job["links"].toArray();int k=0;
    for(int c=0;c<h->getNumChains();++c)
      for(int l=0;l<h->getChain(c)->getNumLinks();++l)
        h->getChain(c)->getLink(l)->setTran(pose(links[k++].toArray()));
    if(k!=links.size())return 6;
    h->updateJointValuesFromDynamics();
  }
  w->findAllContacts();h->getBase()->fix();
  w->resetDynamics();w->turnOnDynamics();
  auto motor=job["motors"].toArray();
  for(int i=0;i<h->getNumDOF();++i)h->getDOF(i)->setDesiredPos(motor[i].toDouble());
  if(job["dynamic_closure"].toBool() && !load && !control)h->autoGrasp(false,1.0);
  const double pin=load||control?0.:3.;
  const auto handBase=h->getTran();
  const auto fixedObject=o->getTran();
  if(pin>0)o->setUseDynamics(false);
  double zero[6]={};
  auto engine=w->getDynamicsEngine();auto wrench=job["wrench"].toArray();
  const int frames=control?12:(load?780:900);
  QJsonArray trace;QString status="ok";
  for(int frame=0;frame<=frames;++frame){
    double t=frame/60.;

    if(pin>0 && frame==181){o->setUseDynamics(true);o->setVelocity(zero);o->setAccel(zero);}
    int substeps=0;
    while(w->getWorldTime()+1e-10<t){
      double before=w->getWorldTime();
      double scale=load?std::min(1.,std::max(0.,before-2.)):0.;
      double f[6]={0.,0.,-9810.*o->getMass(),0.,0.,0.};
      for(int k=0;k<6;++k)f[k]+=scale*wrench[k].toDouble()*(k<3?1e6:1e9);
      if(t>pin || pin==0)o->addExtWrench(f);
      if(engine->stepDynamics()!=0||w->getWorldTime()<=before||++substeps>10000) {
        status="solver_error";break;
      }
    }
    if(status!="ok")break;
    if(pin>0 && t<=pin && (o->getTran().translation()-fixedObject.translation()).norm()>1e-6){status="pin_drift";break;}
    if((handBase.translation()-h->getTran().translation()).norm()>1.0 || handBase.rotation().angularDistance(h->getTran().rotation())>.015){status="fixed_base_drift";break;}
    auto rec=encode(o->getTran()); rec.append(contact(o));rec.append(w->getWorldTime());trace.append(rec);
    if(!control && rec[2].toDouble()<job["drop_below_mm"].toDouble()){status="dropped";break;}
  }
  QJsonObject output;QJsonArray target;
  for(int i=0;i<h->getNumDOF();++i)target.append(h->getDOF(i)->getDesiredPos());
  output["motor_targets"]=target;output["status"]=status;output["trace"]=trace;
  output["object"]=encode(o->getTran());output["hand"]=encode(h->getTran());output["links"]=linkPoses(h);
  h->updateJointValuesFromDynamics();h->updateDOFFromJoints(nullptr);
  QString posture;QTextStream os(&posture);os.setRealNumberPrecision(17);h->writeDOFVals(os);os.flush();
  output["full_posture"]=posture;
  QFile outputFile(argv[4]);if(!outputFile.open(QIODevice::WriteOnly))return 7;
  outputFile.write(QJsonDocument(output).toJson(QJsonDocument::Compact));outputFile.close();
  std::_Exit(0);
}
